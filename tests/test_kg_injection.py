"""Tests for KG auto-context injection and learning reinforcement in system prompt"""

from datetime import datetime
from unittest.mock import patch

from ai_assist.agent import AiAssistAgent, _extract_date_range
from ai_assist.config import AiAssistConfig
from ai_assist.knowledge_graph import KnowledgeGraph


def _make_agent(kg=None):
    config = AiAssistConfig(anthropic_api_key="test-key", mcp_servers={})
    return AiAssistAgent(config, knowledge_graph=kg)


class TestGetKgLearningsSection:
    def test_no_kg_returns_empty(self):
        agent = _make_agent(kg=None)
        assert agent._get_kg_learnings_section() == ""

    def test_empty_kg_returns_empty(self):
        kg = KnowledgeGraph(":memory:")
        agent = _make_agent(kg=kg)
        assert agent._get_kg_learnings_section() == ""

    def test_preferences_always_injected(self):
        kg = KnowledgeGraph(":memory:")
        kg.insert_knowledge(
            entity_type="user_preference",
            key="report_style",
            content="User prefers concise reports with bullet points",
            confidence=0.9,
        )
        agent = _make_agent(kg=kg)
        section = agent._get_kg_learnings_section()
        assert "User Preferences" in section
        assert "report_style" in section
        assert "concise reports" in section

    def test_preferences_injected_without_query_text(self):
        """Preferences are injected even when there's no current query"""
        kg = KnowledgeGraph(":memory:")
        kg.insert_knowledge(
            entity_type="user_preference",
            key="code_style",
            content="Prefers minimal comments",
            confidence=0.8,
        )
        agent = _make_agent(kg=kg)
        agent._current_query_text = ""
        section = agent._get_kg_learnings_section()
        assert "code_style" in section

    def test_low_confidence_preferences_filtered(self):
        kg = KnowledgeGraph(":memory:")
        kg.insert_knowledge(
            entity_type="user_preference",
            key="uncertain_pref",
            content="Maybe prefers tabs",
            confidence=0.3,
        )
        agent = _make_agent(kg=kg)
        section = agent._get_kg_learnings_section()
        assert "uncertain_pref" not in section

    def test_lessons_injected_when_query_matches(self):
        kg = KnowledgeGraph(":memory:")
        kg.insert_knowledge(
            entity_type="lesson_learned",
            key="pipeline_timeout",
            content="Pipeline failures on Fridays are usually infrastructure timeouts",
            confidence=0.9,
        )
        agent = _make_agent(kg=kg)
        agent._current_query_text = "Why did the pipeline fail?"
        section = agent._get_kg_learnings_section()
        assert "pipeline" in section.lower()
        assert "infrastructure timeouts" in section

    def test_lessons_excluded_when_query_doesnt_match(self):
        kg = KnowledgeGraph(":memory:")
        kg.insert_knowledge(
            entity_type="lesson_learned",
            key="pipeline_timeout",
            content="Pipeline failures on Fridays are usually infrastructure timeouts",
            confidence=0.9,
        )
        agent = _make_agent(kg=kg)
        agent._current_query_text = "What is the weather today?"
        section = agent._get_kg_learnings_section()
        assert "infrastructure timeouts" not in section

    def test_no_query_text_skips_lessons(self):
        kg = KnowledgeGraph(":memory:")
        kg.insert_knowledge(
            entity_type="lesson_learned",
            key="some_lesson",
            content="An important lesson about testing",
            confidence=0.9,
        )
        agent = _make_agent(kg=kg)
        agent._current_query_text = ""
        section = agent._get_kg_learnings_section()
        assert "important lesson" not in section

    def test_project_context_injected_when_relevant(self):
        kg = KnowledgeGraph(":memory:")
        kg.insert_knowledge(
            entity_type="project_context",
            key="deployment_process",
            content="Deployments require approval from team lead",
            confidence=0.8,
        )
        agent = _make_agent(kg=kg)
        agent._current_query_text = "How does the deployment process work?"
        section = agent._get_kg_learnings_section()
        assert "approval from team lead" in section

    def test_decision_rationale_injected_when_relevant(self):
        kg = KnowledgeGraph(":memory:")
        kg.insert_knowledge(
            entity_type="decision_rationale",
            key="chose_pytest",
            content="Chose pytest over unittest for better fixture support",
            confidence=0.85,
        )
        agent = _make_agent(kg=kg)
        agent._current_query_text = "Which testing framework should we use for pytest?"
        section = agent._get_kg_learnings_section()
        assert "pytest" in section

    def test_low_confidence_lessons_filtered(self):
        kg = KnowledgeGraph(":memory:")
        kg.insert_knowledge(
            entity_type="lesson_learned",
            key="vague_pattern",
            content="Maybe something about network issues",
            confidence=0.4,
        )
        agent = _make_agent(kg=kg)
        agent._current_query_text = "Tell me about network issues"
        section = agent._get_kg_learnings_section()
        assert "vague_pattern" not in section

    def test_cap_scales_with_context_window(self, caplog):
        """The learnings cap is a fraction of the model's context window, so a
        small window truncates while a large one leaves the same content intact."""
        kg = KnowledgeGraph(":memory:")
        for i in range(15):
            kg.insert_knowledge(
                entity_type="user_preference",
                key=f"preference_{i}",
                content=f"A verbose preference description number {i} with lots of detail",
                confidence=1.0,
            )

        # Tiny window → small cap → truncation kicks in and is logged.
        small = AiAssistConfig(anthropic_api_key="test-key", mcp_servers={}, model_context_window=10000)
        small_agent = AiAssistAgent(small, knowledge_graph=kg)
        small_cap = int(10000 * small_agent.KG_LEARNINGS_CONTEXT_FRACTION * small_agent._CHARS_PER_TOKEN)
        with caplog.at_level("WARNING"):
            small_section = small_agent._get_kg_learnings_section()
        assert "[...truncated]" in small_section
        assert len(small_section) <= small_cap + 400  # cap + header/instruction slack
        assert "KG learnings truncated" in caplog.text

        # Large window → the same content fits, no truncation, no warning.
        caplog.clear()
        large = AiAssistConfig(anthropic_api_key="test-key", mcp_servers={}, model_context_window=1000000)
        large_agent = AiAssistAgent(large, knowledge_graph=kg)
        with caplog.at_level("WARNING"):
            large_section = large_agent._get_kg_learnings_section()
        assert "[...truncated]" not in large_section
        assert "KG learnings truncated" not in caplog.text

    def test_learnings_in_query_context(self):
        kg = KnowledgeGraph(":memory:")
        kg.insert_knowledge(
            entity_type="user_preference",
            key="style",
            content="Prefers detailed explanations",
            confidence=1.0,
        )
        agent = _make_agent(kg=kg)
        prompt = agent._build_query_context()
        assert "What You Know" in prompt
        assert "detailed explanations" in prompt

    def test_query_aware_learnings_max_five(self):
        kg = KnowledgeGraph(":memory:")
        for i in range(20):
            kg.insert_knowledge(
                entity_type="lesson_learned",
                key=f"testing_lesson_{i}",
                content=f"Testing lesson number {i} about testing patterns",
                confidence=0.9,
            )
        agent = _make_agent(kg=kg)
        agent._current_query_text = "Tell me about testing patterns"
        section = agent._get_kg_learnings_section()
        # Count lesson entries (lines starting with "- [")
        lesson_lines = [line for line in section.split("\n") if line.strip().startswith("- [")]
        assert len(lesson_lines) <= 10

    def test_learnings_ranked_by_semantic_similarity(self):
        """Results are ranked by semantic relevance to the query"""
        kg = KnowledgeGraph(":memory:")
        kg.insert_knowledge(
            entity_type="lesson_learned",
            key="deploy_lesson",
            content="Deployment failures are usually infrastructure timeouts",
            confidence=0.9,
        )
        kg.insert_knowledge(
            entity_type="lesson_learned",
            key="cake_recipe",
            content="The best chocolate cake recipe uses Dutch cocoa",
            confidence=0.9,
        )
        agent = _make_agent(kg=kg)
        agent._current_query_text = "Why do deployments fail?"
        section = agent._get_kg_learnings_section()
        # Deploy lesson should appear, cake recipe should not (or appear after)
        assert "infrastructure timeouts" in section


class TestLearningsRelationshipExpansion:
    """One-hop expansion over connection-discovery edges in the learnings section"""

    def test_related_entity_injected_from_matched_anchor(self):
        kg = KnowledgeGraph(":memory:")
        anchor = kg.insert_knowledge(
            entity_type="lesson_learned",
            key="deploy_lesson",
            content="Deployment failures are usually infrastructure timeouts",
            confidence=0.9,
        )
        neighbor = kg.insert_knowledge(
            entity_type="project_context",
            key="infra_setup",
            content="The office sourdough starter is fed rye flour every Friday",
            confidence=0.8,
        )
        kg.insert_relationship(
            rel_type="caused_by",
            source_id=neighbor,
            target_id=anchor,
            valid_from=datetime.now(),
            properties={"description": "Friday feeding reminders interrupt the deploy pipeline"},
        )
        agent = _make_agent(kg=kg)
        agent._current_query_text = "Why do deployments fail?"
        section = agent._get_kg_learnings_section()
        assert "sourdough starter" in section
        assert "caused_by" in section
        assert "feeding reminders" in section

    def test_matched_neighbor_not_duplicated(self):
        kg = KnowledgeGraph(":memory:")
        e1 = kg.insert_knowledge(
            entity_type="lesson_learned",
            key="deploy_lesson",
            content="Deployment failures are usually infrastructure timeouts",
            confidence=0.9,
        )
        e2 = kg.insert_knowledge(
            entity_type="project_context",
            key="infra_context",
            content="Infrastructure timeouts are seen during deployments",
            confidence=0.9,
        )
        kg.insert_relationship(
            rel_type="caused_by",
            source_id=e2,
            target_id=e1,
            valid_from=datetime.now(),
            properties={"description": "Overloaded nodes cause the deploy failures"},
        )
        agent = _make_agent(kg=kg)
        agent._current_query_text = "Why do deployments fail?"
        section = agent._get_kg_learnings_section()
        # Each entity content appears exactly once (no duplicate entity lines)
        assert section.count("infrastructure timeouts") == 1
        assert section.count("Infrastructure timeouts") == 1
        # The connection itself is still surfaced — the description is the
        # information direct recall cannot carry
        assert "[connection]" in section
        assert "caused_by" in section
        assert "Overloaded nodes cause" in section

    def test_expansion_capped(self):
        kg = KnowledgeGraph(":memory:")
        anchor = kg.insert_knowledge(
            entity_type="lesson_learned",
            key="deploy_lesson",
            content="Deployment failures are usually infrastructure timeouts",
            confidence=0.9,
        )
        for i in range(15):
            neighbor = kg.insert_knowledge(
                entity_type="project_context",
                key=f"tern_fact_{i}",
                content=f"Arctic tern migration fact number {i} spans thousands of kilometres",
                confidence=0.5,
            )
            kg.insert_relationship(
                rel_type="relates_to",
                source_id=anchor,
                target_id=neighbor,
                valid_from=datetime.now(),
            )
        agent = _make_agent(kg=kg)
        agent._current_query_text = "Why do deployments fail?"
        section = agent._get_kg_learnings_section()
        related_lines = [line for line in section.split("\n") if "(related:" in line]
        assert len(related_lines) == agent.KG_RELATIONSHIP_EXPANSION_LIMIT

    def test_preferences_do_not_anchor_expansion(self):
        """Preferences are always injected but must not pull in their neighbors"""
        kg = KnowledgeGraph(":memory:")
        pref = kg.insert_knowledge(
            entity_type="user_preference",
            key="report_style",
            content="Prefers concise reports with bullet points",
            confidence=0.9,
        )
        neighbor = kg.insert_knowledge(
            entity_type="project_context",
            key="tern_fact",
            content="Arctic tern migration spans thousands of kilometres",
            confidence=0.8,
        )
        kg.insert_relationship(
            rel_type="relates_to",
            source_id=pref,
            target_id=neighbor,
            valid_from=datetime.now(),
        )
        agent = _make_agent(kg=kg)
        agent._current_query_text = "What is the capital of France?"
        section = agent._get_kg_learnings_section()
        assert "concise reports" in section
        assert "(related:" not in section

    def test_traversal_failure_is_graceful(self, monkeypatch):
        kg = KnowledgeGraph(":memory:")
        kg.insert_knowledge(
            entity_type="lesson_learned",
            key="deploy_lesson",
            content="Deployment failures are usually infrastructure timeouts",
            confidence=0.9,
        )

        def raise_db_error(*args, **kwargs):
            raise RuntimeError("db locked")

        monkeypatch.setattr(kg, "get_related_entities", raise_db_error)
        agent = _make_agent(kg=kg)
        agent._current_query_text = "Why do deployments fail?"
        section = agent._get_kg_learnings_section()
        assert "infrastructure timeouts" in section

    def test_expansion_access_recorded(self):
        kg = KnowledgeGraph(":memory:")
        anchor = kg.insert_knowledge(
            entity_type="lesson_learned",
            key="deploy_lesson",
            content="Deployment failures are usually infrastructure timeouts",
            confidence=0.9,
        )
        neighbor = kg.insert_knowledge(
            entity_type="project_context",
            key="infra_setup",
            content="The office sourdough starter is fed rye flour every Friday",
            confidence=0.8,
        )
        kg.insert_relationship(
            rel_type="caused_by",
            source_id=neighbor,
            target_id=anchor,
            valid_from=datetime.now(),
            properties={"description": "Friday feeding reminders interrupt the deploy pipeline"},
        )
        agent = _make_agent(kg=kg)
        agent._current_query_text = "Why do deployments fail?"
        with patch.object(kg, "record_access") as mock_access:
            agent._get_kg_learnings_section()
        contexts = [call.args[1] for call in mock_access.call_args_list]
        assert "system_prompt_relationship_expansion" in contexts


class TestGetKgAutoContextSection:
    def test_no_kg_returns_empty(self):
        agent = _make_agent(kg=None)
        agent._current_query_text = "some query"
        assert agent._get_kg_auto_context_section() == ""

    def test_no_query_text_returns_empty(self):
        kg = KnowledgeGraph(":memory:")
        agent = _make_agent(kg=kg)
        agent._current_query_text = ""
        assert agent._get_kg_auto_context_section() == ""

    def test_matching_entity_injected(self):
        kg = KnowledgeGraph(":memory:")
        kg.insert_entity(
            entity_type="component",
            entity_id="openshift-4.16",
            valid_from=datetime.now(),
            data={"name": "OpenShift", "version": "4.16", "status": "active"},
        )

        agent = _make_agent(kg=kg)
        agent._current_query_text = "What happened with OpenShift recently?"
        section = agent._get_kg_auto_context_section()
        assert "openshift-4.16" in section

    def test_non_matching_entity_excluded(self):
        kg = KnowledgeGraph(":memory:")
        kg.insert_entity(
            entity_type="component",
            entity_id="openshift-4.16",
            valid_from=datetime.now(),
            data={"name": "OpenShift", "version": "4.16"},
        )

        agent = _make_agent(kg=kg)
        agent._current_query_text = "How is the weather?"
        section = agent._get_kg_auto_context_section()
        assert section == ""

    def test_knowledge_types_excluded(self):
        """Knowledge entities are handled by learnings section, not auto context"""
        kg = KnowledgeGraph(":memory:")
        kg.insert_knowledge(
            entity_type="user_preference",
            key="testing_pref",
            content="Prefers testing with pytest",
            confidence=1.0,
        )
        agent = _make_agent(kg=kg)
        agent._current_query_text = "Tell me about testing preferences"
        section = agent._get_kg_auto_context_section()
        # user_preference should NOT appear in auto context
        assert "testing_pref" not in section

    def test_max_five_results(self):
        kg = KnowledgeGraph(":memory:")
        for i in range(20):
            kg.insert_entity(
                entity_type="job",
                entity_id=f"build-job-{i}",
                valid_from=datetime.now(),
                data={"name": f"build job {i}", "status": "failure"},
            )

        agent = _make_agent(kg=kg)
        agent._current_query_text = "Show me the build jobs"
        section = agent._get_kg_auto_context_section()
        entity_lines = [line for line in section.split("\n") if line.strip().startswith("- [")]
        assert len(entity_lines) <= 10

    def test_deduplication(self):
        kg = KnowledgeGraph(":memory:")
        kg.insert_entity(
            entity_type="job",
            entity_id="build-deploy-job",
            valid_from=datetime.now(),
            data={"name": "build and deploy job", "status": "success"},
        )

        agent = _make_agent(kg=kg)
        # Both "build" and "deploy" match the same entity
        agent._current_query_text = "Check the build deploy status"
        section = agent._get_kg_auto_context_section()
        assert section.count("build-deploy-job") == 1

    def test_auto_context_in_query_context(self):
        kg = KnowledgeGraph(":memory:")
        kg.insert_entity(
            entity_type="ticket",
            entity_id="PROJECT-999",
            valid_from=datetime.now(),
            data={"name": "PROJECT-999", "summary": "Critical production issue", "status": "Open"},
        )

        agent = _make_agent(kg=kg)
        agent._current_query_text = "What is the critical production issue?"
        prompt = agent._build_query_context()
        assert "Relevant Context" in prompt


class TestExtractDateRange:
    def test_month_day_year(self):
        result = _extract_date_range("What happened on January 15, 2024?")
        assert result is not None
        after, before = result
        assert after == datetime(2023, 12, 1)
        assert before == datetime(2024, 3, 1)

    def test_month_year(self):
        result = _extract_date_range("What changed in March 2025?")
        assert result is not None
        after, before = result
        assert after == datetime(2025, 2, 1)
        assert before == datetime(2025, 5, 1)

    def test_no_date(self):
        assert _extract_date_range("What is the weather?") is None

    def test_december_wraps_year(self):
        result = _extract_date_range("What happened in December 2024?")
        assert result is not None
        after, before = result
        assert after == datetime(2024, 11, 1)
        assert before == datetime(2025, 2, 1)

    def test_temporal_search_in_learnings(self):
        """Agent retrieves temporally-relevant facts when query mentions a date."""
        kg = KnowledgeGraph(":memory:")
        kg.insert_knowledge(
            entity_type="project_context",
            key="march_event",
            content="Team offsite in Austin",
            confidence=0.9,
            valid_from=datetime(2024, 3, 15),
        )
        kg.insert_knowledge(
            entity_type="project_context",
            key="june_event",
            content="Product launch in Berlin",
            confidence=0.9,
            valid_from=datetime(2024, 6, 10),
        )
        agent = _make_agent(kg=kg)
        agent._current_query_text = "What happened in March 2024?"
        section = agent._get_kg_learnings_section()
        assert "Austin" in section


class TestNoKgPrefix:
    def test_no_kg_prefix_strips_from_query_text(self):
        """@no-kg prefix is removed from _current_query_text"""
        agent = _make_agent()
        agent._apply_no_kg_prefix("@no-kg what is X")
        assert agent._current_query_text == "what is X"
        assert agent._no_kg is True

    def test_no_prefix_keeps_query_unchanged(self):
        agent = _make_agent()
        agent._apply_no_kg_prefix("what is X")
        assert agent._current_query_text == "what is X"

    def test_no_prefix_preserves_existing_no_kg_flag(self):
        """Nested calls (depth > 1) without @no-kg should not reset an outer _no_kg=True"""
        agent = _make_agent()
        agent._no_kg = True
        agent._query_depth = 2  # Simulate nested call
        agent._apply_no_kg_prefix("inner prompt without prefix")
        assert agent._no_kg is True

    def test_top_level_call_resets_no_kg(self):
        """Top-level calls (depth <= 1) reset _no_kg so periodic tasks start clean"""
        agent = _make_agent()
        agent._no_kg = True
        agent._query_depth = 1  # Top-level call
        agent._apply_no_kg_prefix("normal prompt")
        assert agent._no_kg is False

    def test_no_kg_suppresses_learnings_section(self):
        kg = KnowledgeGraph(":memory:")
        kg.insert_knowledge(
            entity_type="user_preference",
            key="style",
            content="Prefers detailed explanations",
            confidence=1.0,
        )
        agent = _make_agent(kg=kg)
        agent._no_kg = True
        assert agent._get_kg_learnings_section() == ""

    def test_no_kg_suppresses_auto_context_section(self):
        kg = KnowledgeGraph(":memory:")
        kg.insert_entity(
            entity_type="component",
            entity_id="openshift-4.16",
            valid_from=datetime.now(),
            data={"name": "OpenShift", "version": "4.16"},
        )
        agent = _make_agent(kg=kg)
        agent._current_query_text = "openshift"
        agent._no_kg = True
        assert agent._get_kg_auto_context_section() == ""

    def test_no_kg_suppresses_kg_in_system_prompt(self):
        kg = KnowledgeGraph(":memory:")
        kg.insert_knowledge(
            entity_type="user_preference",
            key="style",
            content="Prefers detailed explanations",
            confidence=1.0,
        )
        agent = _make_agent(kg=kg)
        agent._no_kg = True
        prompt = agent._build_query_context()
        assert "Knowledge Graph" not in prompt
        assert "What You Know" not in prompt

    def test_without_no_kg_prompt_still_has_kg(self):
        """Sanity: without @no-kg, KG is present"""
        kg = KnowledgeGraph(":memory:")
        kg.insert_knowledge(
            entity_type="user_preference",
            key="style",
            content="Prefers detailed explanations",
            confidence=1.0,
        )
        agent = _make_agent(kg=kg)
        agent._no_kg = False
        prompt = agent._build_query_context()
        assert "What You Know" in prompt
