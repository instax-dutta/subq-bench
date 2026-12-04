from __future__ import annotations

from subq_bench.charts import generate_xy_charts
from subq_bench.suites.hf_benchmarks import _extract_mc_choice, grade_aalcr_answer
from subq_bench.suites.ssa_stress import build_ssa_stress_cases, grade_ssa_stress


def test_ssa_stress_builders_and_graders():
    cases = build_ssa_stress_cases(4_000)
    assert [c.task for c in cases] == [
        "absence_detection",
        "dense_global_counting",
        "near_duplicate_code",
        "last_write_wins",
    ]
    # 1. Absence detection
    sc, ok, _ = grade_ssa_stress(cases[0], "EP-04, EP-11, EP-17")
    assert ok is True and sc == 1.0
    sc_fp, ok_fp, _ = grade_ssa_stress(cases[0], "EP-01, EP-04, EP-11, EP-17")
    assert ok_fp is False and sc_fp < 1.0

    # 2. Dense counting
    cnt = cases[1].expected["count"]
    sc2, ok2, _ = grade_ssa_stress(cases[1], str(cnt))
    assert ok2 is True and sc2 == 1.0
    sc2_near, ok2_near, _ = grade_ssa_stress(cases[1], str(cnt - 18))
    assert ok2_near is False and 0.85 <= sc2_near < 1.0

    # 3. Near-duplicate code
    sc3, ok3, _ = grade_ssa_stress(cases[2], "compute_fee_v11 uses 0.082")
    assert ok3 is True and sc3 == 1.0

    # 4. Last write wins
    v13 = cases[3].expected["val_13"]
    v25 = cases[3].expected["val_25"]
    sc4, ok4, _ = grade_ssa_stress(cases[3], f"#13={v13}, FINAL={v25}")
    assert ok4 is True and sc4 == 1.0


def test_hf_graders():
    assert _extract_mc_choice("Analysis...\nFinal Answer: C") == "C"
    assert _extract_mc_choice("(B)") == "B"
    assert grade_aalcr_answer("1. Airline Industry (12)\n2. Accommodation Industry (4)", "1. Airline Industry (12)\n2. Accommodation Industry (4)") is True
    assert grade_aalcr_answer("45%", "The share was 45% in FY24.") is True
    assert grade_aalcr_answer("45%", "The share was 12% in FY24.") is False


def test_charts_generation_empty_results(tmp_path):
    outputs = generate_xy_charts(results_dir=tmp_path, out_dir=tmp_path / "charts")
    assert len(outputs) == 5
    for png, svg in outputs:
        assert png.exists() and png.stat().st_size > 1000
        assert svg.exists() and svg.stat().st_size > 1000
