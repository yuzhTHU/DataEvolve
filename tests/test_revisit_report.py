"""The search conclusion distinguishes attained prediction from an audited ceiling."""
import unittest

from src.search.revisit_report import describe_revisit_result


def reading(status, upper, *, method="constant", score=-.00003):
    return {"witness": {"method": method}, "witness_r2": score,
            "ceiling": {"status": status, "screened_upper": upper,
                        "conservative_upper": upper if status == "supported" else 1.}}


class RevisitReportTests(unittest.TestCase):
    def test_attainable_floor_separates_the_observed_and_population_witnesses(self):
        floor = {"empirical_witness": "pysr", "empirical_lower": .94, "population_lower": .89,
                 "population_witness": "affine", "confidence": .95, "witnesses": {"affine": {"n_blocks": 7}}}
        text = describe_revisit_result(reading("supported", 1), {"status": "ok", "test_r2": .94, "formula_floor": floor})
        self.assertIn("0.94000（PySR 公式）", text)
        self.assertIn("7 个间隔块", text)
        self.assertIn("0.89000（线性公式）", text)

    def test_uninformative_winner_but_another_representation_can_be_screened(self):
        steps = [{"op": "node_mean"}]
        train = reading("inconclusive", .0577)
        rows = [{"round": 0, "steps": steps, "score": -.00003, "details": train},
                {"round": 1, "steps": [{"op": "group_mean", "labels": "acs"}],
                 "score": -.0001, "details": reading("supported", .1011)}]
        result = describe_revisit_result(train, {"status": "ok", "test_r2": -.0002},
                                         steps=steps, candidates=rows)
        self.assertTrue(result.startswith("留出测试"))
        for expected in ("后续提案都没有超过这个起点", "所有配置的训练预测器", "测试段平均增量", "平方误差高 0.02%",
                         "不足以确认筛查估计 0.0577", "1/2", "按 acs 分组取均值", "0.1011"):
            self.assertIn(expected, result)

    def test_constant_baseline_uses_train_mean_and_reports_shuffle_control(self):
        steps = [{"op": "causal_narrowband", "period": 32, "half_life": 8}]
        train = reading("supported", .44, method="local_affine", score=.20)
        result = describe_revisit_result(
            train, {"status": "ok", "test_r2": .2, "baselines": {"train_mean_r2": -.25, "affine_r2": .21},
                    "time_shuffle_control": {"status": "ok", "n": 8, "min_r2": .18, "max_r2": .27}},
            steps=steps, candidates=[{"round": 0, "steps": [], "score": .01, "details": reading("unavailable", 1)},
                                     {"round": 0, "steps": steps, "score": .20, "details": train}])
        for expected in ("训练段平均增量", "平方误差低 36.00%", "线性公式 R² 为 0.2100", "第 0 轮的起点方案",
                         "更细尺度", "0.2400", "最高训练 R² 为 0.0100", "同一公式", "[0.1800, 0.2700]",
                         "打乱时序也出现了至少同样高的分数"):
            self.assertIn(expected, result)

    def test_exceeding_cap_and_missing_test_are_distinct(self):
        train = reading("supported", .3)
        measured = describe_revisit_result(train, {"status": "ok", "test_r2": .7})
        self.assertIn("高出上界估计 0.4000", measured)
        disabled = describe_revisit_result(train, {"status": "disabled"})
        self.assertIn("尚无公式的留出测试成绩", disabled)
        self.assertNotIn("这次公式低于", disabled)

    def test_affine_baseline_above_cap_withholds_screening_advice_for_that_winner(self):
        train = reading("supported", .3)
        rows = [{"round": 0, "steps": [], "score": .2, "details": train},
                {"round": 1, "steps": [{"op": "node_mean"}], "score": .1, "details": reading("unavailable", 1.)}]
        text = describe_revisit_result(train, {"status": "ok", "test_r2": .2,
                                               "baselines": {"train_mean_r2": 0., "affine_r2": .4}},
                                       candidates=rows)
        self.assertIn("超过这项上界估计", text)
        self.assertIn("没有可用来筛除方案的上界", text)

    def test_polynomial_witness_can_exceed_affine_and_challenge_screening(self):
        train = reading("supported", .5)
        rows = [{"round": 0, "steps": [], "score": .2, "details": train},
                {"round": 1, "steps": [{"op": "node_mean"}], "score": .1, "details": reading("unavailable", 1.)}]
        floor = {"empirical_lower": .61, "empirical_witness": "chebyshev2",
                 "population_lower": .53, "population_witness": "chebyshev2", "confidence": .95,
                 "witnesses": {"affine": {"empirical_r2": .45}, "chebyshev2": {"empirical_r2": .61, "n_blocks": 8},
                               "chebyshev3": {"empirical_r2": .58}}}
        result = describe_revisit_result(train, {"status": "ok", "test_r2": .48, "formula_floor": floor},
                                         candidates=rows)
        for expected in ("0.61000（二次多项式）", "ΔR² +0.16000", "0.53000（二次多项式）",
                         "超过这项上界估计", "没有可用来筛除方案的上界"):
            self.assertIn(expected, result)

    def test_polynomial_loss_is_shown_when_another_degree_is_unavailable(self):
        floor = {"empirical_lower": .8, "empirical_witness": "affine", "population_lower": None,
                 "witnesses": {"affine": {"empirical_r2": .8}, "chebyshev2": {"empirical_r2": .79},
                               "chebyshev3": {"empirical_r2": None}}}
        text = describe_revisit_result(reading("supported", 1), {"status": "ok", "test_r2": .76, "formula_floor": floor})
        self.assertIn("0.80000（线性公式）", text)
        self.assertIn("ΔR² -0.01000", text)
