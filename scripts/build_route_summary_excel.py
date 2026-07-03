from __future__ import annotations

from datetime import datetime
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.table import Table, TableStyleInfo
from openpyxl.utils import get_column_letter


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "AFAC2026_路线汇总.xlsx"

COLUMNS = [
    "任务",
    "版本",
    "技术路线名",
    "具体的技术实现",
    "并行线下评估结果",
    "天池线上评估结果",
    "状态",
    "文件或日志",
    "备注",
]

ROWS = [
    {
        "任务": "A1",
        "版本": "submit01_best_start / A1 baseline",
        "技术路线名": "XGBoost + LightGBM + Label Propagation 图节点分类融合",
        "具体的技术实现": "稀疏节点属性 + 图标签分布特征 + SGC/多跳图传播特征；3 seed XGBoost 多分类 + 3 seed LightGBM 多分类 + 图 Label Propagation；融合权重 xgb=0.16, lgb=0.06, lp=0.78, alpha=0.98。",
        "并行线下评估结果": "原始内部验证 accuracy=0.7708228167592125；后续 random CV 不再作为唯一晋级标准。",
        "天池线上评估结果": "A1=0.7612，当前线上确认最佳 A1 锚点。",
        "状态": "当前 A1 线上锚点 / 默认回退基线",
        "文件或日志": "online_submissions/2026-06-29/submit_01_best_start；submission/A1.csv；logs/trajectory_A1.json",
        "备注": "后续 A1 必须与该线上锚点对比；0.7612 按 split A1 记录处理。",
    },
    {
        "任务": "A2",
        "版本": "v15/current",
        "技术路线名": "Production ranker + cold distillation student + GRU4Rec adaptive fusion",
        "具体的技术实现": "统计/规则 production ranker；cold-start LR/XGB；sequence XGB；cold student；非空历史 GRU4Rec；按历史长度自适应融合。",
        "并行线下评估结果": "eval_v15/V7-style offline NDCG 约 0.5053；后续同跑 v15 约 0.5031/0.5042。",
        "天池线上评估结果": "A2=0.4947 参考锚点。",
        "状态": "A2 原始强基线，v20/v21 的底座",
        "文件或日志": "submission/A2_v15.csv；/home/huangyk/AFAC2026/scripts/submit_v15.py；logs/eval_v15.log",
        "备注": "A2 v20/v21 均在该 rank-list 体系上继续增强。",
    },
    {
        "任务": "A1",
        "版本": "submit02_a1_noleak_gat_a2_v15",
        "技术路线名": "no-leak GAT + XGB/LGB/LP 单 split 增强",
        "具体的技术实现": "GAT 自训练作为低权重多样性信号，与 XGB/LGB/LP 融合；修复早期验证标签泄漏。",
        "并行线下评估结果": "单 split 约 +0.0025，提升很小，后续判定为验证噪声风险。",
        "天池线上评估结果": "A1=0.7601，低于 submit01 A1=0.7612。",
        "状态": "拒绝",
        "文件或日志": "online_submissions/2026-06-29/submit_02_a1_noleak_gat_a2_v15",
        "备注": "A2 与 v15 相同，回退来自 A1。",
    },
    {
        "任务": "A1",
        "版本": "submit03_a1_reweighted_a2_v20_fusion",
        "技术路线名": "no-GAT reweighted XGB/LGB/LP",
        "具体的技术实现": "XGB/LGB/LP 无 GAT；alpha=0.98, xgb=0.34, lgb=0.08, lp=0.50。",
        "并行线下评估结果": "5 split mean delta=+0.006360424028268552；wins=5/5。",
        "天池线上评估结果": "A1=0.7532，低于 submit01 A1=0.7612。",
        "状态": "拒绝",
        "文件或日志": "/home/huangyk/AFAC2026/submission/A1_reweighted_xgb_lgb_lp_alpha098.csv；logs/a1_parallel/a1_robust_cv_nogat_20260629.json",
        "备注": "随机/普通 5 split 与线上不对齐；触发 core gate 评估系统重构。",
    },
    {
        "任务": "A1",
        "版本": "submit04_a1_gat_cv180_a2_v20_fusion",
        "技术路线名": "no-leak GAT cv180 + XGB/LGB/LP",
        "具体的技术实现": "GAT epochs=180, pseudo rounds=3；alpha=0.98, xgb=0.34, lgb=0.08, lp=0.50, gat=0.08。",
        "并行线下评估结果": "5 split mean delta=+0.01181221605249876；wins=5/5。",
        "天池线上评估结果": "A1=0.7554，低于 submit01 A1=0.7612。",
        "状态": "拒绝",
        "文件或日志": "/home/huangyk/AFAC2026/submission/A1_noleak_gat_cv180_alpha098.csv；logs/a1_parallel/a1_robust_cv_gat_resume_20260629.json",
        "备注": "强 CV 仍失败，说明 full-data/GAT pseudo-label 路径与线上分布不稳。",
    },
    {
        "任务": "A2",
        "版本": "v20 fusion / submit04 A2",
        "技术路线名": "v15 + base + cold student + GRU + two-stage rank-list fusion",
        "具体的技术实现": "保留 v15 rank lists，融合 production base、cold student、GRU、two-stage；weights: v15=0.8, base=0.2, student=8.0, gru=0.1, two_stage=0.8。",
        "并行线下评估结果": "v15 rerun NDCG=0.5030803113387331；fusion=0.5071491391697038；delta=+0.004068827830970734。",
        "天池线上评估结果": "A2=0.5003，高于 v15 A2=0.4947。",
        "状态": "线上确认有效，当前 A2 强路线",
        "文件或日志": "/home/huangyk/AFAC2026/submission/A2_v20_fusion.csv；logs/a2_parallel/fusion_search_20260629.json；scripts/submit_v20_fusion.py",
        "备注": "A2 后续围绕该 fusion 路线继续增强。",
    },
    {
        "任务": "A1",
        "版本": "2026-06-30 core gate eval system",
        "技术路线名": "线上对齐 core gate 评估系统",
        "具体的技术实现": "用 degree_high、degree_low、test_edge_high 三个 stress split 作为 A1 晋级 gate；随机 CV 仅作辅助诊断。",
        "并行线下评估结果": "submit03-vs-submit01 在三个 gate 方向均匹配线上：degree_high -0.03586，degree_low -0.04899，test_edge_high -0.001515。",
        "天池线上评估结果": "用 submit01 A1=0.7612、submit03 A1=0.7532、submit04 A1=0.7554 校准。",
        "状态": "当前 A1 晋级评估标准",
        "文件或日志": "/home/huangyk/AFAC2026/logs/a1_parallel/a1_online_aligned_eval_gpu7_20260630.json；scripts/a1_online_aligned_eval.py",
        "备注": "解决普通 5 split 正向但线上反向的问题。",
    },
    {
        "任务": "A1",
        "版本": "submit05 candidate / lp-heavy coregate",
        "技术路线名": "LP-heavy XGB/LGB/LP core-gate candidate",
        "具体的技术实现": "固定 core-gate 搜索最优配置：alpha=0.90, xgb=0.04, lgb=0.02, lp=0.94；特征与 a1_core_gate_search.py 保持一致。",
        "并行线下评估结果": "core gate mean delta=+0.0148148148148148；min delta=+0.0010101010101010166；wins=3/3；degree_high +0.02828, degree_low +0.01515, test_edge_high +0.00101。",
        "天池线上评估结果": "submit05 A1=0.7430，低于 submit01 A1=0.7612。",
        "状态": "线上拒绝；core gate 体系需重构",
        "文件或日志": "/home/huangyk/AFAC2026/submission/A1_lp_heavy_coregate_a090_x004_l002_lp094.csv；/home/huangyk/AFAC2026/logs/a1_parallel/a1_core_gate_search_gpu7_20260630.json；scripts/a1_submit_lp_heavy_coregate.py",
        "备注": "第一个 clean pass core gate 的 A1 候选，但线上大幅失败；submit05 必须作为新的负样本校准。",
    },
    {
        "任务": "A1",
        "版本": "C&S core gate search",
        "技术路线名": "Correct & Smooth 后处理",
        "具体的技术实现": "在 submit01-style raw XGB/LGB/LP 概率上测试 APPNP smoothing 和 Correct&Smooth；仅用 inner-train labels，不用 valid labels。",
        "并行线下评估结果": "best correct_smooth_a0.9_i100：mean delta=+0.009764309764309734，wins=2/3，但 test_edge_high=-0.005555555555555647；passing=0。",
        "天池线上评估结果": "未提交。",
        "状态": "拒绝，除非后续做 bucket-specific 保护 test_edge_high",
        "文件或日志": "/home/huangyk/AFAC2026/logs/a1_parallel/a1_core_gate_cs_search_gpu7_20260630.json；scripts/a1_core_gate_cs_search.py",
        "备注": "degree gates 有增益，但核心 test-neighborhood gate 下降。",
    },
    {
        "任务": "A2",
        "版本": "v21 bucket fusion / submit05 A2 candidate",
        "技术路线名": "v20 fusion 的历史长度 bucket-specific 增强",
        "具体的技术实现": "按 empty、len1、len2_3、len4p 分桶使用不同 v15/base/student/gru/two_stage 融合权重。",
        "并行线下评估结果": "v21 bucket best=0.5088177135441782；same-run v15=0.5042230329388289；delta vs v15=+0.004594680605349288；delta vs v20 validation≈+0.0016685743744744。",
        "天池线上评估结果": "submit05 A2=0.5003，与 v20 online A2=0.5003 持平。",
        "状态": "线上持平；不晋级为新 A2 基线",
        "文件或日志": "/home/huangyk/AFAC2026/submission/A2_v21_bucket_fusion.csv；logs/a2_parallel/fusion_search_v21_bucket_20260630.json；scripts/a2_submit_v21_bucket_fusion.py",
        "备注": "基于 v20 线上有效路线继续分桶增强；线下 v21 增益未转化为线上增益。",
    },
    {
        "任务": "A2",
        "版本": "V19 kfold student",
        "技术路线名": "K-fold teacher logits cold student distillation",
        "具体的技术实现": "5-fold GRU teacher logits 训练 cold student，再与规则/GRU 融合。",
        "并行线下评估结果": "V19 best=0.4948；V7 baseline=0.4909；delta=+0.0039，但未超过 v15/current/v20 路线。",
        "天池线上评估结果": "未提交。",
        "状态": "不晋级",
        "文件或日志": "/home/huangyk/AFAC2026/logs/a2_parallel/eval_v19_kfold_student_cpu_20260629.log",
        "备注": "可作为 cold-start 子模块参考，不作为整体 A2 替换。",
    },
    {
        "任务": "A2",
        "版本": "kfold student standalone",
        "技术路线名": "K-fold student standalone ablation",
        "具体的技术实现": "单独验证 kfold cold student 对 cold-only 和 overall 的贡献。",
        "并行线下评估结果": "Rule cold=0.3543；Student cold=0.3928；Delta=+0.0385；Best overall=0.4705。",
        "天池线上评估结果": "未提交。",
        "状态": "不作为整体提交；cold 子信号有价值",
        "文件或日志": "/home/huangyk/AFAC2026/logs/a2_parallel/kfold_student_cpu_20260629.log",
        "备注": "cold-only 有明显提升，但 overall 不够。",
    },
    {
        "任务": "A2",
        "版本": "two-stage ensemble",
        "技术路线名": "两阶段 category -> item GRU ensemble",
        "具体的技术实现": "先预测类别再预测 item，多 seed two-stage rank lists 与规则/GRU 融合。",
        "并行线下评估结果": "overall≈0.4914，低于当前 A2 v15/v20/v21。",
        "天池线上评估结果": "未提交。",
        "状态": "不晋级；作为 v20/v21 fusion 的辅助 rank list 保留",
        "文件或日志": "/home/huangyk/AFAC2026/logs/a2_parallel/ensemble_2stage_cpu_20260629.log；submit_v20/v21 使用 two_stage rank lists",
        "备注": "单独不强，但 fusion 中有贡献。",
    },
    {
        "任务": "A2",
        "版本": "LGB ranker",
        "技术路线名": "LightGBM LambdaRank reranker",
        "具体的技术实现": "候选集 + 用户候选特征 + LGBMRanker 直接优化 ranking/NDCG。",
        "并行线下评估结果": "CPU/GPU run 报 IndexError/CUDA 问题，尚未形成可用结果。",
        "天池线上评估结果": "未提交。",
        "状态": "待修脚本后再评估",
        "文件或日志": "/home/huangyk/AFAC2026/logs/a2_parallel/lgb_ranker_cpu_20260629.log；/home/huangyk/AFAC2026/logs/a2_parallel/lgb_ranker_fixed_gpu7_20260629.log",
        "备注": "只建议作为 v20/v21 candidate pool reranker，不替代当前 fusion 主线。",
    },
    {
        "任务": "A2",
        "版本": "v22 co-vis short-history candidate",
        "技术路线名": "v20 + co-visitation/session-kNN 短历史保守重排",
        "具体的技术实现": "以 v20_fusion 为底座，保护 top3，只对 len1/len2_3 用户使用 item-to-target co-vis/session-kNN rank list，weight=0.1；empty 和 len4p 完全不动。",
        "并行线下评估结果": "5 seed short-history validation：mean delta=+0.0033240672908027903，wins=5/5；len1 +0.0032932993388712474，len2_3 +0.006795778787596407，empty=0，len4p=0。",
        "天池线上评估结果": "待提交。",
        "状态": "已生成 full-data A2 候选，等待与安全 A1 组合或单独 A2 验证",
        "文件或日志": "/home/huangyk/AFAC2026/submission/A2_v22_covis_short_w010_top3.csv；logs/a2_parallel/a2_covis_short_multiseed_20260630.json；scripts/a2_submit_v22_covis_short.py",
        "备注": "比 v21 更保守：只改 len1 15.15%、len2_3 21.86%，不改 empty/len4p。",
    },
]


def main() -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "路线汇总"
    ws.append(COLUMNS)
    for row in ROWS:
        ws.append([row.get(col, "") for col in COLUMNS])

    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    thin = Side(style="thin", color="D9E2F3")
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = Border(bottom=thin)

    status_colors = [
        ("拒绝", "F4CCCC"),
        ("不晋级", "F4CCCC"),
        ("待修脚本后再评估", "FCE5CD"),
        ("正在生成", "FFF2CC"),
        ("准备 submit05", "D9EAD3"),
        ("当前", "D9EAD3"),
        ("线上确认有效", "D9EAD3"),
    ]
    for row_idx in range(2, ws.max_row + 1):
        status = ws.cell(row_idx, 7).value or ""
        fill = None
        for key, color in status_colors:
            if key in status:
                fill = PatternFill("solid", fgColor=color)
                break
        for col_idx in range(1, ws.max_column + 1):
            cell = ws.cell(row_idx, col_idx)
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            cell.border = Border(bottom=thin)
            if fill and col_idx == 7:
                cell.fill = fill

    widths = {
        "A": 8,
        "B": 30,
        "C": 36,
        "D": 60,
        "E": 54,
        "F": 32,
        "G": 28,
        "H": 66,
        "I": 46,
    }
    for col, width in widths.items():
        ws.column_dimensions[col].width = width
    for row_idx in range(2, ws.max_row + 1):
        ws.row_dimensions[row_idx].height = 78
    ws.row_dimensions[1].height = 28
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    table_ref = f"A1:{get_column_letter(ws.max_column)}{ws.max_row}"
    table = Table(displayName="AFAC2026Routes", ref=table_ref)
    table.tableStyleInfo = TableStyleInfo(
        name="TableStyleMedium2",
        showFirstColumn=False,
        showLastColumn=False,
        showRowStripes=True,
        showColumnStripes=False,
    )
    ws.add_table(table)

    meta = wb.create_sheet("说明")
    meta.append(["字段", "说明"])
    meta.append(["更新时间", datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
    meta.append(["用途", "AFAC2026 A1/A2 技术路线、线下评估、线上评估、版本与状态跟踪。"])
    meta.append(["维护规则", "每天新增天池提交版本后追加新行，保留线上 split 分数和对应 A1/A2 文件路径。"])
    for cell in meta[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center")
    meta.column_dimensions["A"].width = 18
    meta.column_dimensions["B"].width = 100
    for row in meta.iter_rows():
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)

    wb.save(OUT)

    check = load_workbook(OUT, data_only=False)
    assert "路线汇总" in check.sheetnames
    assert check["路线汇总"].max_row == len(ROWS) + 1
    assert check["路线汇总"].max_column == len(COLUMNS)
    print(f"saved={OUT}")
    print(f"rows={check['路线汇总'].max_row}, cols={check['路线汇总'].max_column}")


if __name__ == "__main__":
    main()
