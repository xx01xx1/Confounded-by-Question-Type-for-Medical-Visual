"""Cross-dataset analysis + core figure. Pure analysis, no GPU needed.
Reads the three results CSVs, writes figures/fig_core.png and results/summary_table.csv."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

CSV_MAP = {'VQA-RAD (dev)': 'results/dev350.csv',
           'VQA-RAD (test)': 'results/test280.csv',
           'SLAKE': 'results/slake280.csv'}

def main(csv_map=CSV_MAP, out_png="figures/fig_core.png",
         out_table="results/summary_table.csv"):
    dfs = {k: pd.read_csv(v) for k, v in csv_map.items()}
    rows = []
    for name, df in dfs.items():
        print(f"{name:14s} | N={len(df):4d} | acc={df['correct'].mean():.1%} "
              f"| shift={df['shift'].mean():.1%} | img_strong={df['img_strong'].mean():.1%}")
        for sig in ['img_strong', 'high_entropy']:
            for qt in ['closed', 'open']:
                sub = df[df['qtype'] == qt]
                g = sub.groupby(sig)['correct'].agg(['mean', 'count'])
                gv = lambda v: (g.loc[v, 'mean'], int(g.loc[v, 'count'])) if v in g.index else (np.nan, 0)
                wm, wc = gv(False); sm, sc = gv(True)
                rows.append({'dataset': name, 'signal': sig, 'qtype': qt,
                             'weak_acc': wm, 'weak_n': wc, 'strong_acc': sm, 'strong_n': sc,
                             'gap': (sm - wm) if not (np.isnan(sm) or np.isnan(wm)) else np.nan})
    summary = pd.DataFrame(rows)
    summary.to_csv(out_table, index=False)

    sig_label = {'img_strong': 'Counterfactual signal', 'high_entropy': 'Semantic entropy'}
    qts = ['closed', 'open']; datasets = list(dfs.keys())
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), sharey=True)
    for r, sig in enumerate(['img_strong', 'high_entropy']):
        for c, name in enumerate(datasets):
            ax = axes[r][c]
            sub = summary[(summary.dataset == name) & (summary.signal == sig)].set_index('qtype')
            x = np.arange(len(qts)); w = 0.36
            ax.bar(x - w/2, [sub.loc[q, 'weak_acc'] for q in qts], w,
                   label='low / weak', color='#9bb8d3', edgecolor='white')
            ax.bar(x + w/2, [sub.loc[q, 'strong_acc'] for q in qts], w,
                   label='high / strong', color='#1f5c8b', edgecolor='white')
            ax.set_xticks(x); ax.set_xticklabels(qts); ax.set_ylim(0, 1.0)
            if c == 0: ax.set_ylabel(sig_label[sig] + '\naccuracy')
            if r == 0: ax.set_title(name)
            for s in ['top', 'right']: ax.spines[s].set_visible(False)
            ax.grid(axis='y', alpha=0.25); ax.set_axisbelow(True)
    axes[0][2].legend(fontsize=8, frameon=False)
    fig.suptitle('Reliability signals stratified by question type, across datasets')
    plt.tight_layout(); plt.savefig(out_png, dpi=180, bbox_inches='tight')
    print("saved", out_png, "and", out_table)

if __name__ == "__main__":
    main()
