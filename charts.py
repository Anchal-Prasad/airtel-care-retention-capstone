import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    closed = tickets[tickets["resolution_hours"].notna() & tickets["city"].isin(METROS)]
    means = closed.groupby("city")["resolution_hours"].mean().reindex(METROS)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(means.index, means.values)
    ax.set_ylim(0, max(means.values) * 1.15)
    ax.set_ylabel("Mean Resolution Hours")
    ax.set_title(f"Hyderabad averages {means['Hyderabad']:.1f}h resolution vs Bengaluru {means['Bengaluru']:.1f}h")
    return fig


def chart_resolution_hist(tickets):
    closed = tickets[tickets["resolution_hours"].notna()]
    med = closed["resolution_hours"].median()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(closed["resolution_hours"], bins=25)
    ax.set_xlabel("Resolution Hours")
    ax.set_ylabel("Ticket Count")
    ax.set_title(f"Resolution time distribution across {len(closed)} closed tickets (median {med:.1f}h)")
    return fig


def chart_corr_heatmap(features):
    num_df = features.select_dtypes(include="number").drop(columns=["churned"], errors="ignore")
    corr = num_df.corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, ax=ax, cmap="coolwarm", center=0, annot=False)
    ax.set_title(f"Feature correlation matrix across {corr.shape[0]} numeric columns")
    return fig