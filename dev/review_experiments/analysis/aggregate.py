"""Collect test-partition metrics (as in manuscript Table comparison_models) for frozen vs MPRCL-trained features."""
import json, os, sys

R = os.path.join(os.environ.get("REPO", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))), "dev/data_private/results/whole_brain")
B = os.path.join(R, sys.argv[1] if len(sys.argv) > 1 else "backbone_ctrl")
MODELS = ["resnet10", "resnet50", "resnet101", "cnn_pretrained_model", "large_scale_medical",
          "brainiac", "fomo25", "random_baseline"]


def row(d):
    try:
        m = json.load(open(os.path.join(d, "metrics.json")))
        s = json.load(open(os.path.join(d, "spearman_metrics.json")))
    except FileNotFoundError:
        return None
    t = lambda k: [x for x in m["bias"][k]["partition"] if x["partition"] == "test"][0]
    sp = s["bias"]["spearman_r"]["partition"]["test"]
    return dict(mAP5=100 * t("top_5")["mAP@k"], mS5=100 * t("top_5")["success@k"], mS1=100 * t("top_1")["success@k"],
                rho=sp["mean"], rho_sd=sp["std"], nq5=t("top_5")["evaluated_queries"], nq1=t("top_1")["evaluated_queries"])


fmt = lambda r: "  (missing)" if r is None else \
    f"{r['mAP5']:6.1f} {r['mS5']:6.1f} {r['mS1']:6.1f} {r['rho']:7.3f} (sd {r['rho_sd']:.3f}) n5={r['nq5']} n1={r['nq1']}"
print(f"{'model':22s} {'arm':8s} {'mAP@5':>6s} {'mS@5':>6s} {'mS@1':>6s} {'rho':>7s}")
for M in MODELS:
    for arm, d in [("frozen", os.path.join(B, M, "frozen")), ("MPRCL", os.path.join(B, M))]:
        print(f"{M:22s} {arm:8s} {fmt(row(d))}")
for name, d in [("VAE (existing)", "eval__vae_emb"), ("NeuroCBIR (existing)", "eval__d_32__ahn_02__lsn_02__asn_02__pn_005")]:
    print(f"{name:22s} {'':8s} {fmt(row(os.path.join(R, d)))}")
