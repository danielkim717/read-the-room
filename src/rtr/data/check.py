"""Data check report (데이터 점검): pair composition, window counts, Δ statistics, HR ground-truth coverage."""
from __future__ import annotations

import pandas as pd

from ..config import ALL_PAIRS, Paths
from ..utils.metrics import ccc
from .labels import add_incongruence, build_window_table


def hr_coverage(paths: Paths, pids) -> pd.DataFrame:
    meta = pd.read_csv(paths.metadata / "subjects.csv").set_index("pid")
    out = []
    for pid in pids:
        s, e = meta.loc[pid, "startTime"], meta.loc[pid, "endTime"]
        dur = (e - s) / 1000
        row = {"pid": pid}
        for name, f in [("polar", paths.extracted / "neurosky_polar_data" / str(pid) / "Polar_HR.csv"),
                        ("e4", paths.extracted / "e4_data" / str(pid) / "E4_HR.csv")]:
            if f.exists():
                d = pd.read_csv(f)
                d = d[(d.timestamp >= s) & (d.timestamp < e) & (d.value > 0)]
                row[f"{name}_cov"] = round(d.timestamp.floordiv(1000).nunique() / dur, 2)
            else:
                row[f"{name}_cov"] = None
        out.append(row)
    return pd.DataFrame(out)


def report(paths: Paths, deltas=(1.0, 1.5, 2.0)) -> str:
    W = build_window_table(paths)
    vid = sorted(W.loc[W.video, "pid"].unique())
    lines = ["# 데이터 점검 리포트", ""]
    both = [p for p in ALL_PAIRS if p[0] in vid and p[1] in vid]
    one = [p for p in ALL_PAIRS if (p[0] in vid) != (p[1] in vid)]
    none = [p for p in ALL_PAIRS if p[0] not in vid and p[1] not in vid]
    lines += [f"- 영상 공개 {len(vid)}명: {[int(v) for v in vid]}",
              f"- 두 명 모두 공개 {len(both)}쌍: {both}",
              f"- 한 명만 공개 {len(one)}쌍: {one}",
              f"- 비공개 {len(none)}쌍: {none}",
              f"- 5초 창: 전체 {len(W)} / 영상 공개 {int(W.video.sum())}", ""]
    lines += [f"- 외부평가자 평균 valence SD: 전체 {W.ext_valence.std():.3f}, 참가자 내 {W.groupby('pid').ext_valence.std().mean():.3f}"
              f" / 본인 valence 참가자 내 SD {W.groupby('pid').self_valence.std().mean():.3f}",
              f"- CCC(self, external mean): valence {ccc(W.self_valence, W.ext_valence):.3f}, arousal {ccc(W.self_arousal, W.ext_arousal):.3f}",
              f"- Δ_valence mean {W.d_valence.mean():.2f} (sd {W.d_valence.std():.2f}), Δ_arousal mean {W.d_arousal.mean():.2f} (sd {W.d_arousal.std():.2f})", ""]
    lines += ["| δ | 집합 | I_val | I_aro | 둘 중 하나 | I_val 상위 1쌍 비중 |", "|---|---|---|---|---|---|"]
    for d in deltas:
        add_incongruence(W, d)
        for name, sub in [("전체32", W), ("영상21", W[W.video])]:
            per_pair = sub.groupby("pair").I_val.sum()
            top = per_pair.max() / max(per_pair.sum(), 1)
            lines.append(f"| {d} | {name} | {sub.I_val.mean():.3f} | {sub.I_aro.mean():.3f} | "
                         f"{(sub.I_val | sub.I_aro).mean():.3f} | {top:.2f} |")
    lines += ["", "## 심박 정답 커버리지 (영상 공개자, 토론 구간)", "",
              hr_coverage(paths, vid).to_markdown(index=False)]
    return "\n".join(lines)
