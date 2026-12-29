"""Unified action scheduler — handles timer, event, and one-shot actions"""

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .action_engine import ActionEngine
from .action_loader import ActionLoader
from .action_model import ActionDefinition, TriggerMatcher
from .agent import AiAssistAgent
from .event_sources import EventContext, EventSourceManager
from .state import StateManager
from .tasks import TaskLoader

logger = logging.getLogger(__name__)

# One-time actions due within this window still run at startup (catch-up); older
# ones never will, so they are archived as expired.
_CATCH_UP_WINDOW = timedelta(hours=24)


class ActionScheduler:
    """Unified scheduler for all action types"""

    def __init__(
        self,
        agent: AiAssistAgent,
        state_manager: StateManager,
        schedule_file: Path,
    ) -> None:
        self.agent = agent
        self.state_manager = state_manager
        self.schedule_file = schedule_file
        self.loader = ActionLoader(schedule_file)
        self.engine = ActionEngine(agent, state_manager)
        self.matcher = TriggerMatcher()

        self.actions: list[ActionDefinition] = []
        self.timer_handles: list[asyncio.Task[None]] = []
        self.startup_handles: list[asyncio.Task[None]] = []
        self.event_source_manager: EventSourceManager | None = None
        self.running = False
        self._debounce_tasks: dict[str, asyncio.Task[None]] = {}
        self._debounce_events: dict[str, list[EventContext]] = {}
        self._executing: set[str] = set()
        self._last_completed: dict[str, float] = {}
        self._self_write_time: float = 0.0
        self._reload_lock = asyncio.Lock()  # concurrent reloads would orphan timers
        self._resume_event = asyncio.Event()

    def load_actions(self) -> list[ActionDefinition]:
        self.loader.ensure_defaults()
        self._archive_stale_once_actions()
        try:
            self.actions = self.loader.load_actions()
        except Exception:
            logger.exception("Error loading actions from %s", self.schedule_file)
            self.actions = []
        return self.actions

    async def start(self) -> list[asyncio.Task[None]]:
        self.running = True
        self.load_actions()

        tasks: list[asyncio.Task[None]] = []

        for action in self.actions:
            if not action.enabled:
                logger.warning("Skipping disabled action: %s", action.name)
                continue

            if action.trigger_type == "once" and action.status in ("completed", "failed"):
                continue

            if action.is_time_based:
                handle = asyncio.create_task(self._schedule_timer_action(action), name=action.name)
                self.timer_handles.append(handle)
                tasks.append(handle)
                logger.info("Scheduled action: %s (trigger: %s)", action.name, action.trigger_type)
            elif action.is_startup:
                handle = asyncio.create_task(self._run_startup_action(action), name=action.name)
                self.startup_handles.append(handle)
                tasks.append(handle)
                logger.info("Started startup action: %s", action.name)
            elif action.is_event_based:
                logger.info("Loaded event action: %s (trigger: %s)", action.name, action.trigger_type)

        # Under the reload lock: a reload during start-up would otherwise create a
        # second manager and orphan the listeners of the first one.
        async with self._reload_lock:
            await self._start_event_sources()

        return tasks

    async def reload(self) -> None:
        import time

        if time.monotonic() - self._self_write_time < 2.0:
            return

        async with self._reload_lock:
            await self._reload_locked()

    async def _reload_locked(self) -> None:
        logger.info("Reloading actions...")

        await self._stop_event_sources()

        surviving: list[asyncio.Task[None]] = []
        to_cancel: list[asyncio.Task[None]] = []
        for handle in self.timer_handles:
            if handle.get_name() in self._executing:
                surviving.append(handle)
            else:
                to_cancel.append(handle)
                handle.cancel()
        if to_cancel:
            await asyncio.gather(*to_cancel, return_exceptions=True)

        self.timer_handles = list(surviving)

        self.load_actions()

        scheduled_names = {h.get_name() for h in self.timer_handles}
        for action in self.actions:
            if not action.enabled:
                continue
            if action.is_time_based and action.name not in scheduled_names:
                handle = asyncio.create_task(self._schedule_timer_action(action), name=action.name)
                self.timer_handles.append(handle)

        # Startup actions: keep the running ones that stay enabled, cancel the
        # others, and start the ones this reload added or re-enabled.
        enabled_startup = {a.name: a for a in self.actions if a.enabled and a.is_startup}
        surviving_startup: list[asyncio.Task[None]] = []
        cancelled_startup: list[asyncio.Task[None]] = []
        for handle in self.startup_handles:
            if handle.get_name() in enabled_startup:
                surviving_startup.append(handle)
            else:
                cancelled_startup.append(handle)
                handle.cancel()
        if cancelled_startup:
            await asyncio.gather(*cancelled_startup, return_exceptions=True)
        self.startup_handles = list(surviving_startup)
        running_startup = {h.get_name() for h in self.startup_handles}
        for name, action in enabled_startup.items():
            if name not in running_startup:
                handle = asyncio.create_task(self._run_startup_action(action), name=name)
                self.startup_handles.append(handle)
                logger.info("Started startup action: %s", name)

        await self._start_event_sources()
        logger.info("Reloaded %d action(s)", len(self.actions))

    async def stop(self) -> None:
        self.running = False
        await self._stop_event_sources()
        for handle in self.timer_handles:
            handle.cancel()
        if self.timer_handles:
            await asyncio.gather(*self.timer_handles, return_exceptions=True)
        self.timer_handles.clear()
        for handle in self.startup_handles:
            handle.cancel()
        if self.startup_handles:
            await asyncio.gather(*self.startup_handles, return_exceptions=True)
        self.startup_handles.clear()

    async def _start_event_sources(self) -> None:
        # Never leave a previous manager's listeners running (e.g. duplicate MQTT
        # clients knocking each other off the broker)
        await self._stop_event_sources()
        event_configs = self.loader.load_event_source_configs()
        event_actions = [a for a in self.actions if a.is_event_based and a.enabled]

        if not event_actions:
            return
        if not event_configs:
            logger.warning(
                "%d event action(s) configured but no event_sources in %s",
                len(event_actions),
                self.schedule_file,
            )
            return

        self.event_source_manager = EventSourceManager(self.agent)
        self.event_source_manager.register_available_sources(event_configs)

        for action in event_actions:
            source_type = action.trigger.get("type", "")
            source = self.event_source_manager.get_source(source_type)
            if source:
                source.subscribe(action.name, action.trigger)

        self.event_source_manager._event_handler = self._handle_event
        await self.event_source_manager.start()
        logger.info(
            "Started %d event source(s) for %d action(s)",
            len(self.event_source_manager._sources),
            len(event_actions),
        )

    async def _stop_event_sources(self) -> None:
        if self.event_source_manager:
            await self.event_source_manager.stop()
            self.event_source_manager = None

    async def _handle_event(self, event: EventContext) -> None:
        import time

        debounce_seconds = 3.0
        cooldown_seconds = 10.0

        for action in self.actions:
            if not action.enabled or not action.is_event_based:
                continue
            if action.name in self._executing:
                continue
            last_done = self._last_completed.get(action.name, 0.0)
            if time.monotonic() - last_done < cooldown_seconds:
                continue
            if self.matcher.matches(event, action.trigger):
                self._debounce_events.setdefault(action.name, []).append(event)

                if action.name in self._debounce_tasks:
                    self._debounce_tasks[action.name].cancel()

                self._debounce_tasks[action.name] = asyncio.create_task(
                    self._debounced_execute(action, debounce_seconds)
                )

    async def _debounced_execute(self, action: ActionDefinition, delay: float) -> None:
        import time

        await asyncio.sleep(delay)
        events = self._debounce_events.pop(action.name, [])
        self._debounce_tasks.pop(action.name, None)

        if not events:
            return

        combined = events[-1]
        if len(events) > 1:
            combined = EventContext(
                source_type=combined.source_type,
                event_type=combined.event_type,
                payload=f"{len(events)} events received:\n" + "\n".join(e.payload for e in events),
                metadata={**combined.metadata, "event_count": len(events)},
                timestamp=events[0].timestamp,
            )

        logger.info("Event matched: %s (%d signal(s))", action.name, len(events))
        self._executing.add(action.name)
        try:
            result = await self.engine.execute_action(action, event_context=combined)
            if result.success:
                logger.info("%s: completed", action.name)
            else:
                logger.warning("%s: failed - %s", action.name, result.output[:200])
        except Exception:
            logger.exception("Error executing event action '%s'", action.name)
        finally:
            self._executing.discard(action.name)
            self._last_completed[action.name] = time.monotonic()

    def notify_resume(self) -> None:
        """Signal timer tasks to re-check wall-clock time after system resume."""
        self._resume_event.set()

    async def _sleep_until(self, target: datetime) -> None:
        """Sleep until target wall-clock time, resilient to system suspend."""
        while self.running:
            remaining = (target - datetime.now(target.tzinfo)).total_seconds()
            if remaining <= 0:
                return
            self._resume_event.clear()
            sleep_task = asyncio.ensure_future(asyncio.sleep(remaining))
            wake_task = asyncio.ensure_future(self._resume_event.wait())
            tasks = {sleep_task, wake_task}
            try:
                done, pending = await asyncio.wait(
                    tasks,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
            except asyncio.CancelledError:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise

    async def _schedule_timer_action(self, action: ActionDefinition) -> None:
        trigger = action.trigger
        trigger_type = action.trigger_type

        while self.running:
            try:
                if trigger_type == "once":
                    if action.status in ("completed", "failed"):
                        break
                    target_time = datetime.fromisoformat(trigger["at"])
                    if (target_time - datetime.now()).total_seconds() <= 0:
                        break
                    logger.info("%s: scheduled for %s", action.name, target_time.strftime("%Y-%m-%d %H:%M"))
                    await self._sleep_until(target_time)
                    success = await self._execute_timer_action(action)
                    self._finish_once(action, success)
                    break

                elif trigger_type == "schedule":
                    schedule = TaskLoader.parse_schedule_trigger(trigger)
                    next_run = TaskLoader.calculate_next_run(schedule)
                    logger.info("%s: next run at %s", action.name, next_run.isoformat(timespec="minutes"))
                    await self._sleep_until(next_run)

                elif trigger_type == "interval_range":
                    range_str = f"{trigger['every']} between {trigger['between']} and {trigger['and']}"
                    if "days" in trigger:
                        range_str += f" on {trigger['days']}"
                    schedule = TaskLoader.parse_interval_with_range(range_str)
                    next_run = TaskLoader.calculate_next_interval_run(schedule)
                    if (next_run - datetime.now()).total_seconds() > 0:
                        logger.info("%s: next run at %s", action.name, next_run.strftime("%Y-%m-%d %H:%M"))
                        await self._sleep_until(next_run)

                elif trigger_type == "interval":
                    pass  # Execute immediately, then sleep after

                await self._execute_timer_action(action)

                if trigger_type == "interval":
                    interval_seconds = TaskLoader.parse_interval(trigger["every"])
                    await asyncio.sleep(interval_seconds)

            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Error in action '%s'", action.name)
                if trigger_type == "interval":
                    interval_seconds = TaskLoader.parse_interval(trigger["every"])
                    try:
                        await asyncio.sleep(interval_seconds)
                    except asyncio.CancelledError:
                        break

    async def _execute_timer_action(self, action: ActionDefinition) -> bool:
        self._executing.add(action.name)
        try:
            logger.info("Running %s...", action.name)
            result = await self.engine.execute_action(action)
            if result.success:
                logger.info("%s: completed", action.name)
                if result.output:
                    logger.debug("%s", result.output)
            else:
                logger.warning("%s: failed - %s", action.name, result.output[:200])
            return result.success
        finally:
            self._executing.discard(action.name)

    async def _run_startup_action(self, action: ActionDefinition) -> None:
        """Run a startup action for the life of the service.

        The action fires once when the scheduler starts; it is typically a
        never-ending AWL event loop that just blocks inside execute_action. A
        clean completion (an AWL ``control/exit`` event returns normally) ends
        the run; with ``respawn: true`` an abnormal exit relaunches the action
        after ``respawn_delay`` seconds (default 60).
        """
        respawn = bool(action.trigger.get("respawn", False))
        try:
            delay = float(action.trigger.get("respawn_delay", 60))
        except TypeError, ValueError:
            delay = 60.0
        while self.running:
            self._executing.add(action.name)
            try:
                logger.info("Running startup action %s...", action.name)
                result = await self.engine.execute_action(action)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Error in startup action '%s'", action.name)
                result = None
            finally:
                self._executing.discard(action.name)
            if result is not None and result.success:
                logger.info("%s: startup action completed cleanly", action.name)
                break
            if not self.running:
                break
            if not respawn:
                logger.warning("%s: startup action ended without respawn", action.name)
                break
            logger.warning("%s: startup action failed; respawning in %.0fs", action.name, delay)
            await asyncio.sleep(delay)

    def _finish_once(self, action: ActionDefinition, success: bool) -> None:
        """Move a one-time action that just ran from the schedule file to the archive.

        Matches on name *and* time, so another entry with the same name (the same
        reminder for another day) is left alone.
        """
        import time

        status = "completed" if success else "failed"

        def select(candidate: ActionDefinition) -> str | None:
            if (
                candidate.trigger_type == "once"
                and candidate.name == action.name
                and candidate.trigger.get("at") == action.trigger.get("at")
            ):
                candidate.status = status
                candidate.executed_at = datetime.now()
                return status
            return None

        try:
            self._self_write_time = time.monotonic()
            self.loader.archive_actions(select)
        except Exception:
            logger.exception("Failed to archive once-action '%s'", action.name)

    def _archive_stale_once_actions(self) -> None:
        """Archive one-time actions that are finished, or past due beyond the catch-up window."""
        import time

        expired_before = datetime.now() - _CATCH_UP_WINDOW

        def select(candidate: ActionDefinition) -> str | None:
            if candidate.trigger_type != "once":
                return None
            if candidate.status in ("completed", "failed"):
                return candidate.status
            try:
                due = datetime.fromisoformat(candidate.trigger["at"])
            except KeyError, TypeError, ValueError:
                return None
            return "expired" if due < expired_before else None

        try:
            archived = self.loader.archive_actions(select)
        except Exception:
            logger.exception("Failed to archive stale once-actions from %s", self.schedule_file)
            return
        if archived:
            self._self_write_time = time.monotonic()
            logger.info("Archived %d finished or expired one-time action(s)", archived)

    async def run_missed_at_startup(self, now: datetime | None = None) -> None:
        if now is None:
            now = datetime.now()

        lookback = now - _CATCH_UP_WINDOW

        for action in self.actions:
            if not action.enabled:
                continue

            if action.trigger_type == "once":
                if action.status in ("completed", "failed"):
                    continue
                try:
                    target_time = datetime.fromisoformat(action.trigger["at"])
                except ValueError, KeyError:
                    continue
                if target_time > now or target_time < lookback:
                    continue
                logger.info(
                    "Running missed once-action: %s (was due at %s)",
                    action.name,
                    target_time.strftime("%Y-%m-%d %H:%M"),
                )
                try:
                    result = await self.engine.execute_action(action)
                    self._finish_once(action, result.success)
                except Exception:
                    logger.exception("Error running missed once-action '%s'", action.name)
                continue

            if action.trigger_type != "schedule":
                continue

            try:
                schedule = TaskLoader.parse_schedule_trigger(action.trigger)
            except ValueError, KeyError:
                logger.exception("Invalid schedule for %s", action.name)
                continue

            deadline = now.astimezone(UTC) if "timezone" in schedule else now
            last_scheduled = TaskLoader.calculate_next_run(schedule, deadline - _CATCH_UP_WINDOW)
            if last_scheduled > deadline:
                continue
            if "timezone" in schedule:
                # A short DST day can put two occurrences in the catch-up window.
                following = TaskLoader.calculate_next_run(schedule, last_scheduled)
                if following <= deadline:
                    last_scheduled = following

            state_key = ActionEngine._state_key(action)
            last_run_state = self.state_manager.get_monitor_state(state_key)
            last_check = last_run_state.last_check
            if last_check and "timezone" in schedule:
                last_check = last_check.astimezone(UTC)
            if last_check and last_check >= last_scheduled and last_run_state.last_results.get("last_success", True):
                continue

            logger.info(
                "Running missed action: %s (was due at %s)", action.name, last_scheduled.isoformat(timespec="minutes")
            )
            try:
                await self.engine.execute_action(action)
            except Exception:
                logger.exception("Error running missed action '%s'", action.name)
