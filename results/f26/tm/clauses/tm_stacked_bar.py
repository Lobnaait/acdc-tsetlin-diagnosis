import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("feature_importance_clauses.csv", index_col=0)

class_order = ["NOR", "MINF", "RV", "HCM", "DCM"]          # same order as the SHAP plot
colors = {"NOR": "#008BFB", "MINF": "#A162E8", "RV": "#FF0090",
          "HCM": "#C46A00", "DCM": "#009E60"}
top_n = 15

d = df[class_order]
d = d.loc[d.sum(axis=1).sort_values(ascending=False).index[:top_n]].iloc[::-1]

fig, ax = plt.subplots(figsize=(10, 9))
left = pd.Series(0.0, index=d.index)
for cls in class_order:
    ax.barh(d.index, d[cls], left=left, color=colors[cls], label=cls, height=0.7)
    left += d[cls]

ax.spines[["top", "right"]].set_visible(False)
ax.spines["left"].set_color("#999999")
ax.tick_params(axis="y", length=0, labelsize=13)
ax.tick_params(axis="x", labelsize=12)
ax.set_xlabel("Share of positive clause weight (summed over classes)", fontsize=13)
ax.legend(frameon=False, loc="lower right", fontsize=13)
ax.set_xlim(0, 0.3)
ax.set_xticks([0, 0.1, 0.2, 0.3])
plt.tight_layout()
plt.savefig("tm_feature_importance_stacked.png", dpi=300, bbox_inches="tight")
