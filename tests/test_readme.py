import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text().replace("**", "")


def saved(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def table_row(label, m):
    frauds = m["frauds_caught"] + m["frauds_missed"]
    return (
        f"| {label} | {m['precision']:.1%} | {m['recall']:.1%}"
        f" | {m['frauds_caught']:,} of {frauds:,} | {m['false_alarms']:,} |"
    )


def test_results_table_matches_saved_results():
    credit, online = saved("credit_final"), saved("online_final")
    assert table_row("Credit cards, baseline", credit["baseline"]) in README
    assert table_row("Credit cards, final model", credit["final"]) in README
    assert table_row("Online payments, baseline", online["baseline"]) in README
    assert table_row("Online payments, final model", online["final"]) in README


def test_other_numbers_match_saved_results():
    leaks = saved("online_leaks")
    baseline, final = saved("credit_final").values()
    precision, recall = (final["intervals_95"][key] for key in ("precision", "recall"))
    for text in (
        f"with only {final['false_alarms']} false alarms, where a simple baseline"
        f" raises {baseline['false_alarms']:,}",
        f"catches {leaks['rule_frauds_caught']:,} of {leaks['frauds']:,} frauds"
        f" with {leaks['rule_false_alarms']} false alarms",
        f"PR AUC of {leaks['later_pr_auc_hour_of_day']:.2f},"
        f" against {leaks['later_pr_auc_running_clock']:.2f}",
        f"{baseline['false_alarms'] - final['false_alarms']:,} fewer false alarms",
        f"catches {baseline['frauds_caught'] - final['frauds_caught']} fewer frauds",
        f"precision is likely between {precision[0]:.0%} and {precision[1]:.0%}",
        f"recall between {recall[0]:.0%} and {recall[1]:.0%}",
    ):
        assert text in README


def test_dataset_comparison_matches_saved_results():
    credit, online = (saved(f"{name}_final")["final"] for name in ("credit", "online"))
    assert f"| Final PR AUC | {credit['pr_auc']:.2f} | {online['pr_auc']:.2f} |" in README
    clean, leaked = (
        saved(name)["Class weights"]["at_0.5"]["pr_auc"]
        for name in ("online_imbalance", "online_imbalance_with_balances")
    )
    assert f"jumps from {clean:.2f} to {leaked:.2f}" in README
