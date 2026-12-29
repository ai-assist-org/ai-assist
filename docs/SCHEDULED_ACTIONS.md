# Scheduled Actions

Schedule recurring or one-time actions with optional notifications.

## Recurring schedules

In `~/.ai-assist/event-schedules.json`, add a `schedule` trigger to an action.
For example, this runs every day at 12:15 UTC.

```json
{
  "type": "schedule",
  "at": "12:15",
  "days": "daily",
  "timezone": "UTC"
}
```

Omit `timezone` to keep using the monitor host’s local clock. Set it to
`UTC` or an IANA time zone such as `Europe/Paris` or `America/New_York`.
Both `at` and `days` refer to the selected zone. For example, the UTC
schedule above runs at 13:15 in Paris in winter and 14:15 in summer.
Use `weekdays`, `weekends` or a comma-separated list such as `monday,friday`
to restrict the days.

For explicitly zoned schedules, a time skipped when clocks advance is
skipped for that day. A time that occurs twice runs only at its first
occurrence. Unknown zone names fail validation. Startup and resume use the
same zone when checking for missed runs. The field applies only to
recurring `schedule` triggers.

## Validation before saving

The action tools return an error and leave the file unchanged if a request
contains an unknown field or a field that its trigger cannot use. For
example, put `timezone` inside the `schedule` trigger. A top-level
`timezone`, a misspelled `tz`, or a timezone on an interval is rejected.

For a one-time action, use a future **local** date and time such as
`2099-05-07T14:00:00` in `trigger.at`. One-time triggers do not accept UTC
offsets or named time zones. For reminders, use the time formats below.
A bare clock time that has passed means tomorrow. An explicit `today`
time in the past is rejected. Extra words such as `UTC` are not ignored.

Interval durations use hours, minutes and seconds, for example `2h30m`.
For a range, the end must be later than the start on the same day.
The tools also check direct AWL scripts and their required inputs before
saving. Enabled event actions require a matching `event_sources` configuration.
The agent checks MCP server names against its current configuration.
Runtime availability of external services can still change.

## Usage

In interactive mode, ask the agent to remind you:

```bash
ai-assist /interactive
You: Remind me in 2 hours to check the DCI job status for job-456
```

The agent schedules the action (a one-time action in `~/.ai-assist/event-schedules.json`) → `/monitor` process executes it → You get notified.

## Time Formats

- `in 2 hours`, `in 30 minutes`, `in 1 day`
- `in 3h`, `in 15m`, `in 2d` (short forms)
- `tomorrow at 9am`
- `next monday 10:00`

## Notification Channels

Configured automatically by the agent based on your request:

- **desktop** - System notifications (notify-send on Linux) - truncated to 500 chars
- **file** - Append to `~/.ai-assist/notifications.log` - full result
- **console** - Display in `/monitor` output - full result
- **TUI** - Auto-displayed in interactive mode - full result with Rich formatting

The agent decides the best execution strategy:
- Simple reminders → Just sends notification (no agent query)
- Data queries → Executes via agent, then notifies with results
- Reports → Executes via agent, saves to file (optional notification)

## How Actions Execute

**Reminder-only actions** (`execute_query=False`, stored with `"reminder": true`):
- Send notification directly with your reminder message
- No agent query executed (efficient for simple reminders)
- Example: "Remind me in 1 hour to watch TV" → Shows "Time to watch TV"

**Query/Report actions** (`execute_query=True`, optionally `create_report=True`):
- Execute the prompt via the agent
- Results sent to notification channels and/or saved as report
- Example: "Check failed jobs in 30 minutes and notify me" → Agent queries, notifies with results

## Startup Actions

A `startup` trigger runs when the scheduler starts — typically a never-ending
AWL event loop that consumes an inbox channel for the whole life of the service:

```json
{
  "name": "review-loop",
  "trigger": {"type": "startup", "respawn": true},
  "prompt": "/workspace/workspace/tpci-ai-helpers/awl/review-events.awl",
  "prompt_arguments": {"awl_dir": "/workspace/workspace/tpci-ai-helpers/awl"}
}
```

- The action fires once at scheduler start and again after a hot reload only
  when it was added or re-enabled; one instance runs at a time (the AWL script
  lock is a second guard).
- A never-ending script is the intended steady state: it just blocks inside
  its action while scheduled actions keep firing.
- A clean exit — an AWL `{"type":"control","action":"exit"}` event returns
  normally — ends the run and it stays down until the next scheduler start.
- With `"respawn": true` an abnormal exit relaunches the action after
  `respawn_delay` seconds (default 60).
- Disabling or removing the action takes effect on the next hot reload: the
  running task is cancelled.

## Managing Actions

**View scheduled actions:**
```bash
jq '.actions[] | select(.trigger.type == "once")' ~/.ai-assist/event-schedules.json
```

Each one-time action is named after its description plus its scheduled time, so the same reminder can be scheduled again for another day.

**Finished actions leave the schedule file:** once a one-time action has run, it is moved to `~/.ai-assist/event-schedules-archive.jsonl` (one JSON object per line, with `status`, `archived_at` and `archive_reason`: `completed`, `failed` or `expired`). An action whose time passed more than 24 hours ago without running (the `/monitor` process was down) can no longer run and is archived as `expired`.

```bash
jq -c '{name, status, archive_reason, archived_at}' ~/.ai-assist/event-schedules-archive.jsonl
```

**View notification history:**
```bash
tail -f ~/.ai-assist/notifications.log
```

## Requirements

**The `/monitor` process must be running:**
```bash
ai-assist /monitor &
```

Or in tmux:
```bash
tmux new -d -s ai-assist-monitor 'ai-assist /monitor'
```

**For desktop notifications (Linux):**
```bash
sudo dnf install libnotify  # Fedora/RHEL
sudo apt install libnotify-bin  # Ubuntu/Debian
```

## Periodic Task Notifications

Add notifications to actions in `~/.ai-assist/event-schedules.json`:

```json
{
  "monitors": [
    {
      "name": "critical-failures",
      "prompt": "Check for critical DCI failures",
      "interval": "1h",
      "notify": true,
      "notification_channels": ["desktop", "file"]
    }
  ]
}
```

**Fields:**
- `notify` (boolean) - Enable notifications (default: false)
- `notification_channels` (array) - List of channels (default: ["console"])

## Troubleshooting

**Actions not executing:**
Check `/monitor` is running:
```bash
ps aux | grep "ai-assist /monitor"
```

**Desktop notifications not appearing:**
```bash
which notify-send
notify-send "Test" "Test notification"
```

**Action failed:**
Failures are sent as an error notification; see `~/.ai-assist/notifications.log`.
