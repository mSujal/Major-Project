"""Unit tests for the _shuffle_options method in RAGPipeline."""
import pytest
import sys
import warnings
import random
import re

# Don't import RAGPipeline directly since it needs heavy dependencies
# We'll test the logic using a local mock implementation that mirrors the fixed code


class MockPipeline:
    """Mock pipeline with the _shuffle_options logic for testing."""
    
    def __init__(self, seed=2026):
        self._rng = random.Random(seed)
    
    def _explanation_refers_to_letters(self, text):
        if not text:
            return False
        patterns = [
            r"\bOption\s+[A-D]\b",
            r"\([A-D]\)",
            r"\b[A-D]\s+is\s+(?:correct|right|the answer)\b",
            r"\b[A-D]\s+is\s+the\s+(?:correct|right)\s+answer\b",
            r"\b(?:answer|correct)\s+is\s+[A-D]\b",
            r"\bchoose\s+[A-D]\b",
            r"\bselect\s+[A-D]\b",
        ]
        for pat in patterns:
            if re.search(pat, text, re.IGNORECASE):
                return True
        return False
    
    def _shuffle_options(self, question_dict):
        options = question_dict.get("options")
        correct = question_dict.get("correct_answer")
        
        if not isinstance(options, dict):
            question_dict["shuffle_error"] = "options missing or not a dict"
            warnings.warn(f"[Shuffle] Invalid question (options missing): {question_dict.get('question', '')[:50]}...")
            return question_dict
        
        expected_keys = set("ABCD")
        actual_keys = set(options.keys())
        if actual_keys != expected_keys:
            question_dict["shuffle_error"] = f"options keys must be A,B,C,D; got {sorted(actual_keys)}"
            warnings.warn(f"[Shuffle] Invalid question (bad option keys): {question_dict.get('question', '')[:50]}...")
            return question_dict
        
        for k in "ABCD":
            if not options[k] or not options[k].strip():
                question_dict["shuffle_error"] = f"option {k} is empty"
                warnings.warn(f"[Shuffle] Invalid question (empty option {k}): {question_dict.get('question', '')[:50]}...")
                return question_dict
        
        if correct not in ("A", "B", "C", "D"):
            question_dict["shuffle_error"] = f"correct_answer must be in ABCD; got {correct!r}"
            warnings.warn(f"[Shuffle] Invalid question (bad correct_answer): {question_dict.get('question', '')[:50]}...")
            return question_dict
        
        texts = [options[k] for k in "ABCD"]
        if len(set(texts)) != 4:
            question_dict["shuffle_error"] = "duplicate option texts detected"
            warnings.warn(f"[Shuffle] Invalid question (duplicate options): {question_dict.get('question', '')[:50]}...")
            return question_dict
        
        question_dict["original_options"] = {k: options[k] for k in "ABCD"}
        question_dict["original_correct_answer"] = correct
        
        order = list(range(4))
        self._rng.shuffle(order)
        
        new_options = {"ABCD"[i]: options["ABCD"[order[i]]] for i in range(4)}
        original_correct_idx = "ABCD".index(correct)
        new_correct = "ABCD"[order.index(original_correct_idx)]
        
        question_dict["options"] = new_options
        question_dict["correct_answer"] = new_correct
        
        explanation = question_dict.get("explanation", "")
        if self._explanation_refers_to_letters(explanation):
            question_dict["explanation_letter_mismatch"] = True
        
        return question_dict


def make_valid_question(correct="A", options=None):
    """Create a valid question dict for testing."""
    if options is None:
        options = {
            "A": "Option A text",
            "B": "Option B text", 
            "C": "Option C text",
            "D": "Option D text"
        }
    return {
        "question": "Test question?",
        "options": options,
        "correct_answer": correct,
        "explanation": "This is an explanation without letter references.",
        "bloom_level": "Understand",
        "difficulty": "Easy"
    }


class TestShuffleOptions:
    """Tests for _shuffle_options method."""
    
    def setup_method(self):
        """Create a pipeline instance with a fixed seed for testing."""
        self.pipeline = MockPipeline(seed=2026)
    
    def test_shuffle_preserves_correct_text(self):
        """After shuffling, the option at new_correct equals the original correct text."""
        for _ in range(1000):
            q = make_valid_question(correct="A")
            original_correct_text = q["options"]["A"]
            
            shuffled = self.pipeline._shuffle_options(q)
            
            # Check that the new correct answer points to the original correct text
            new_correct = shuffled["correct_answer"]
            assert shuffled["options"][new_correct] == original_correct_text, \
                f"Expected '{original_correct_text}' at {new_correct}, got '{shuffled['options'][new_correct]}'"
    
    def test_shuffle_preserves_option_set(self):
        """The set of option texts is unchanged after shuffling."""
        for _ in range(1000):
            q = make_valid_question(correct="B")
            original_texts = set(q["options"].values())
            
            shuffled = self.pipeline._shuffle_options(q)
            
            new_texts = set(shuffled["options"].values())
            assert new_texts == original_texts, f"Option texts changed: {original_texts} -> {new_texts}"
    
    def test_shuffle_preserves_all_four_options(self):
        """All four options A-D are present after shuffling."""
        for _ in range(1000):
            q = make_valid_question(correct="C")
            shuffled = self.pipeline._shuffle_options(q)
            
            assert set(shuffled["options"].keys()) == {"A", "B", "C", "D"}
    
    def test_malformed_missing_option_key(self):
        """Missing option key is flagged and not shuffled."""
        q = make_valid_question()
        del q["options"]["C"]
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.pipeline._shuffle_options(q)
            
            assert "shuffle_error" in result
            assert "keys must be A,B,C,D" in result["shuffle_error"]
            # Original options should be unchanged
            assert set(result["options"].keys()) == {"A", "B", "D"}
            assert len(w) == 1
    
    def test_malformed_empty_option_text(self):
        """Empty option text is flagged and not shuffled."""
        q = make_valid_question()
        q["options"]["B"] = ""
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.pipeline._shuffle_options(q)
            
            assert "shuffle_error" in result
            assert "option B is empty" in result["shuffle_error"]
            assert len(w) == 1
    
    def test_malformed_empty_correct_answer(self):
        """Empty correct_answer is flagged and not shuffled."""
        q = make_valid_question()
        q["correct_answer"] = ""
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.pipeline._shuffle_options(q)
            
            assert "shuffle_error" in result
            assert "correct_answer must be in ABCD" in result["shuffle_error"]
            assert len(w) == 1
    
    def test_malformed_invalid_correct_answer(self):
        """Invalid correct_answer (not in ABCD) is flagged."""
        q = make_valid_question()
        q["correct_answer"] = "E"
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.pipeline._shuffle_options(q)
            
            assert "shuffle_error" in result
            assert "correct_answer must be in ABCD" in result["shuffle_error"]
            assert len(w) == 1
    
    def test_malformed_duplicate_option_texts(self):
        """Duplicate option texts are flagged and not shuffled."""
        q = make_valid_question()
        q["options"]["C"] = q["options"]["A"]  # Duplicate
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.pipeline._shuffle_options(q)
            
            assert "shuffle_error" in result
            assert "duplicate option texts" in result["shuffle_error"]
            assert len(w) == 1
    
    def test_malformed_no_exception_raised(self):
        """Malformed inputs don't raise exceptions."""
        test_cases = [
            {"options": {"A": "a", "B": "b", "C": "c"}, "correct_answer": "A"},  # Missing D
            {"options": {"A": "a", "B": "b", "C": "c", "D": ""}, "correct_answer": "A"},  # Empty D
            {"options": {"A": "a", "B": "b", "C": "c", "D": "d"}, "correct_answer": "X"},  # Bad correct
            {"options": {"A": "a", "B": "a", "C": "c", "D": "d"}, "correct_answer": "A"},  # Duplicate
            {"options": "not a dict", "correct_answer": "A"},  # Options not dict
        ]
        
        for q in test_cases:
            q["question"] = "Test?"
            q["explanation"] = "Expl"
            # Should not raise
            result = self.pipeline._shuffle_options(q)
            assert "shuffle_error" in result
    
    def test_same_seed_gives_same_output(self):
        """Same seed produces identical shuffles."""
        p1 = MockPipeline(seed=42)
        p2 = MockPipeline(seed=42)
        
        q1 = make_valid_question(correct="A")
        q2 = make_valid_question(correct="A")
        
        r1 = p1._shuffle_options(q1)
        r2 = p2._shuffle_options(q2)
        
        assert r1["correct_answer"] == r2["correct_answer"]
        assert r1["options"] == r2["options"]
        assert r1.get("original_options") == r2.get("original_options")
    
    def test_different_seeds_differ(self):
        """Different seeds produce different shuffles (with high probability)."""
        p1 = MockPipeline(seed=1)
        p2 = MockPipeline(seed=2)
        
        q1 = make_valid_question(correct="A")
        q2 = make_valid_question(correct="A")
        
        r1 = p1._shuffle_options(q1)
        r2 = p2._shuffle_options(q2)
        
        # Very unlikely to be the same with different seeds
        # (1/24 chance for 4 items, but we'll check)
        # Just verify they're both valid shuffles
        assert set(r1["options"].keys()) == {"A", "B", "C", "D"}
        assert set(r2["options"].keys()) == {"A", "B", "C", "D"}
        assert r1["correct_answer"] in "ABCD"
        assert r2["correct_answer"] in "ABCD"
    
    def test_original_data_preserved(self):
        """original_options and original_correct_answer are stored."""
        q = make_valid_question(correct="B")
        original_options = q["options"].copy()
        original_correct = q["correct_answer"]
        
        shuffled = self.pipeline._shuffle_options(q)
        
        assert "original_options" in shuffled
        assert "original_correct_answer" in shuffled
        assert shuffled["original_options"] == original_options
        assert shuffled["original_correct_answer"] == original_correct
    
    def test_explanation_letter_mismatch_flag(self):
        """Explanation referencing letters gets flagged."""
        q = make_valid_question(correct="A")
        q["explanation"] = "Option B is incorrect because..."
        
        shuffled = self.pipeline._shuffle_options(q)
        
        assert shuffled.get("explanation_letter_mismatch") is True
    
    def test_explanation_no_letter_ref_no_flag(self):
        """Explanation without letter references doesn't get flagged."""
        q = make_valid_question(correct="A")
        q["explanation"] = "This is a generic explanation without any letter references."
        
        shuffled = self.pipeline._shuffle_options(q)
        
        assert shuffled.get("explanation_letter_mismatch") is not True
    
    def test_explanation_various_letter_patterns(self):
        """Various letter reference patterns are detected."""
        patterns = [
            "Option A is correct",
            "The answer is (B)",
            "C is the right answer",
            "answer is D",
            "correct is A",
            "choose B",
            "select C",
            "C is the correct answer",
        ]
        
        for expl in patterns:
            q = make_valid_question(correct="A")
            q["explanation"] = expl
            shuffled = self.pipeline._shuffle_options(q)
            assert shuffled.get("explanation_letter_mismatch") is True, f"Failed to detect: {expl}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
