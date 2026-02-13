import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy import stats

def create_visualizations(csv_path='bart_scores_evaluation.csv', output_dir='visualizations'):
    """
    Create comprehensive visualizations for BART score analysis.
    
    Args:
        csv_path: Path to the CSV file with BART scores
        output_dir: Directory to save visualizations
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    df = pd.read_csv(csv_path)
    
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['font.size'] = 10
    
    # Get number of random samples from columns
    n_samples = len([col for col in df.columns if col.startswith('unaligned_score_')])
    
    print(f"Creating visualizations for {len(df)} cases with {n_samples} random samples each...")
    
    # ============================================================================
    # 1. Distribution Comparison: Aligned vs Mean Unaligned
    # ============================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('BART Score Distributions: Aligned vs Unaligned', fontsize=16, fontweight='bold')
    
    # Histogram
    axes[0, 0].hist(df['aligned_score'], bins=30, alpha=0.6, label='Aligned', color='green', edgecolor='black')
    axes[0, 0].hist(df['mean_unaligned_score'], bins=30, alpha=0.6, label='Mean Unaligned', color='red', edgecolor='black')
    axes[0, 0].axvline(df['aligned_score'].mean(), color='green', linestyle='--', linewidth=2, label=f"Aligned Mean: {df['aligned_score'].mean():.3f}")
    axes[0, 0].axvline(df['mean_unaligned_score'].mean(), color='red', linestyle='--', linewidth=2, label=f"Unaligned Mean: {df['mean_unaligned_score'].mean():.3f}")
    axes[0, 0].set_xlabel('BART Score')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Score Distributions (Histogram)')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # Box plot
    box_data = [df['aligned_score'], df['mean_unaligned_score']]
    bp = axes[0, 1].boxplot(box_data, labels=['Aligned', 'Mean Unaligned'], 
                             patch_artist=True, showmeans=True)
    bp['boxes'][0].set_facecolor('lightgreen')
    bp['boxes'][1].set_facecolor('lightcoral')
    axes[0, 1].set_ylabel('BART Score')
    axes[0, 1].set_title('Score Distributions (Box Plot)')
    axes[0, 1].grid(alpha=0.3)
    
    # Violin plot
    violin_data = pd.DataFrame({
        'Score': list(df['aligned_score']) + list(df['mean_unaligned_score']),
        'Type': ['Aligned']*len(df) + ['Mean Unaligned']*len(df)
    })
    sns.violinplot(data=violin_data, x='Type', y='Score', ax=axes[1, 0], palette=['lightgreen', 'lightcoral'])
    axes[1, 0].set_title('Score Distributions (Violin Plot)')
    axes[1, 0].grid(alpha=0.3)
    
    # KDE plot
    df['aligned_score'].plot(kind='kde', ax=axes[1, 1], label='Aligned', color='green', linewidth=2)
    df['mean_unaligned_score'].plot(kind='kde', ax=axes[1, 1], label='Mean Unaligned', color='red', linewidth=2)
    axes[1, 1].set_xlabel('BART Score')
    axes[1, 1].set_ylabel('Density')
    axes[1, 1].set_title('Score Distributions (KDE)')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/01_distribution_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Created distribution comparison plot")
    
    # ============================================================================
    # 2. Score Difference Analysis
    # ============================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Score Difference Analysis (Aligned - Mean Unaligned)', fontsize=16, fontweight='bold')
    
    # Histogram of differences
    axes[0, 0].hist(df['score_difference_mean'], bins=40, color='purple', alpha=0.7, edgecolor='black')
    axes[0, 0].axvline(0, color='red', linestyle='--', linewidth=2, label='Zero difference')
    axes[0, 0].axvline(df['score_difference_mean'].mean(), color='blue', linestyle='--', linewidth=2, 
                       label=f"Mean: {df['score_difference_mean'].mean():.3f}")
    axes[0, 0].set_xlabel('Score Difference')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Distribution of Score Differences')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # Cumulative distribution
    sorted_diffs = np.sort(df['score_difference_mean'])
    cumulative = np.arange(1, len(sorted_diffs) + 1) / len(sorted_diffs) * 100
    axes[0, 1].plot(sorted_diffs, cumulative, linewidth=2, color='purple')
    axes[0, 1].axvline(0, color='red', linestyle='--', linewidth=2, label='Zero difference')
    axes[0, 1].axhline(50, color='gray', linestyle=':', alpha=0.5)
    axes[0, 1].set_xlabel('Score Difference')
    axes[0, 1].set_ylabel('Cumulative Percentage (%)')
    axes[0, 1].set_title('Cumulative Distribution of Differences')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    
    # Scatter: Aligned vs Difference
    axes[1, 0].scatter(df['aligned_score'], df['score_difference_mean'], alpha=0.5, s=30, color='purple')
    axes[1, 0].axhline(0, color='red', linestyle='--', linewidth=1)
    axes[1, 0].set_xlabel('Aligned Score')
    axes[1, 0].set_ylabel('Score Difference')
    axes[1, 0].set_title('Aligned Score vs Score Difference')
    axes[1, 0].grid(alpha=0.3)
    
    # Performance categorization
    positive_pct = (df['score_difference_mean'] > 0).sum() / len(df) * 100
    negative_pct = (df['score_difference_mean'] < 0).sum() / len(df) * 100
    zero_pct = (df['score_difference_mean'] == 0).sum() / len(df) * 100
    
    categories = ['Aligned > Unaligned\n(Positive)', 'Aligned < Unaligned\n(Negative)', 'Equal\n(Zero)']
    percentages = [positive_pct, negative_pct, zero_pct]
    colors = ['green', 'red', 'gray']
    
    bars = axes[1, 1].bar(categories, percentages, color=colors, alpha=0.7, edgecolor='black')
    axes[1, 1].set_ylabel('Percentage of Cases (%)')
    axes[1, 1].set_title('Performance Categories')
    axes[1, 1].set_ylim(0, 100)
    
    for bar, pct in zip(bars, percentages):
        height = bar.get_height()
        axes[1, 1].text(bar.get_x() + bar.get_width()/2., height,
                       f'{pct:.1f}%', ha='center', va='bottom', fontweight='bold')
    axes[1, 1].grid(alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/02_score_difference_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Created score difference analysis plot")
    
    # ============================================================================
    # 3. Scatter Plot: Aligned vs Mean Unaligned with Regression
    # ============================================================================
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Scatter plot
    ax.scatter(df['mean_unaligned_score'], df['aligned_score'], alpha=0.5, s=50, color='blue', edgecolor='black', linewidth=0.5)
    
    # Diagonal line (y=x)
    min_val = min(df['mean_unaligned_score'].min(), df['aligned_score'].min())
    max_val = max(df['mean_unaligned_score'].max(), df['aligned_score'].max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='y=x (Perfect match)', alpha=0.7)
    
    # Linear regression
    z = np.polyfit(df['mean_unaligned_score'], df['aligned_score'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(df['mean_unaligned_score'].min(), df['mean_unaligned_score'].max(), 100)
    ax.plot(x_line, p(x_line), 'g-', linewidth=2, label=f'Linear fit (y={z[0]:.3f}x+{z[1]:.3f})', alpha=0.7)
    
    # Calculate correlation
    correlation = df['aligned_score'].corr(df['mean_unaligned_score'])
    
    ax.set_xlabel('Mean Unaligned Score', fontsize=12)
    ax.set_ylabel('Aligned Score', fontsize=12)
    ax.set_title(f'Aligned vs Mean Unaligned BART Scores\nPearson Correlation: {correlation:.3f}', 
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/03_aligned_vs_unaligned_scatter.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Created aligned vs unaligned scatter plot")
    
    # ============================================================================
    # 4. Variance Analysis Across Random Samples
    # ============================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Variance Analysis Across Random Unaligned Samples', fontsize=16, fontweight='bold')
    
    # Calculate std dev across random samples for each case
    score_cols = [f'unaligned_score_{i}' for i in range(1, n_samples + 1)]
    df['unaligned_score_std'] = df[score_cols].std(axis=1)
    
    # Histogram of std deviations
    axes[0, 0].hist(df['unaligned_score_std'], bins=30, color='orange', alpha=0.7, edgecolor='black')
    axes[0, 0].axvline(df['unaligned_score_std'].mean(), color='red', linestyle='--', linewidth=2,
                       label=f"Mean Std: {df['unaligned_score_std'].mean():.4f}")
    axes[0, 0].set_xlabel('Standard Deviation Across Random Samples')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Distribution of Sample Variability')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # Scatter: Mean unaligned score vs std dev
    axes[0, 1].scatter(df['mean_unaligned_score'], df['unaligned_score_std'], alpha=0.5, s=30, color='orange')
    axes[0, 1].set_xlabel('Mean Unaligned Score')
    axes[0, 1].set_ylabel('Std Dev Across Samples')
    axes[0, 1].set_title('Mean Score vs Sample Variability')
    axes[0, 1].grid(alpha=0.3)
    
    # Individual sample distributions
    all_sample_data = []
    for i in range(1, n_samples + 1):
        all_sample_data.append(df[f'unaligned_score_{i}'])
    
    bp = axes[1, 0].boxplot(all_sample_data, labels=[f'Sample {i}' for i in range(1, n_samples + 1)],
                            patch_artist=True, showmeans=True)
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
    axes[1, 0].set_xlabel('Random Sample Number')
    axes[1, 0].set_ylabel('BART Score')
    axes[1, 0].set_title('Distribution by Random Sample')
    axes[1, 0].grid(alpha=0.3)
    
    # Violin plot of all samples
    sample_violin_data = pd.DataFrame({
        'Score': [score for scores in all_sample_data for score in scores],
        'Sample': [f'Sample {i}' for i in range(1, n_samples + 1) for _ in range(len(df))]
    })
    sns.violinplot(data=sample_violin_data, x='Sample', y='Score', ax=axes[1, 1], palette='Set2')
    axes[1, 1].set_title('Violin Plot by Random Sample')
    axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/04_variance_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Created variance analysis plot")
    
    # ============================================================================
    # 5. Top and Bottom Performers
    # ============================================================================
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    fig.suptitle('Best and Worst Performing Cases', fontsize=16, fontweight='bold')
    
    # Sort by score difference
    df_sorted = df.sort_values('score_difference_mean', ascending=False)
    
    # Top 20 performers
    top_n = min(20, len(df))
    top_cases = df_sorted.head(top_n)
    
    x_pos = np.arange(top_n)
    axes[0].bar(x_pos, top_cases['aligned_score'], alpha=0.7, label='Aligned Score', color='green')
    axes[0].bar(x_pos, top_cases['mean_unaligned_score'], alpha=0.7, label='Mean Unaligned Score', color='red')
    axes[0].set_xlabel('Case Rank')
    axes[0].set_ylabel('BART Score')
    axes[0].set_title(f'Top {top_n} Cases (Highest Score Difference)')
    axes[0].legend()
    axes[0].grid(alpha=0.3, axis='y')
    
    # Bottom 20 performers
    bottom_cases = df_sorted.tail(top_n)
    
    x_pos = np.arange(top_n)
    axes[1].bar(x_pos, bottom_cases['aligned_score'], alpha=0.7, label='Aligned Score', color='green')
    axes[1].bar(x_pos, bottom_cases['mean_unaligned_score'], alpha=0.7, label='Mean Unaligned Score', color='red')
    axes[1].set_xlabel('Case Rank')
    axes[1].set_ylabel('BART Score')
    axes[1].set_title(f'Bottom {top_n} Cases (Lowest Score Difference)')
    axes[1].legend()
    axes[1].grid(alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/05_top_bottom_performers.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Created top/bottom performers plot")
    
    # ============================================================================
    # 6. Statistical Summary Dashboard
    # ============================================================================
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 2, hspace=0.4, wspace=0.3)
    fig.suptitle('Statistical Summary Dashboard', fontsize=16, fontweight='bold')
    
    # Summary statistics table
    ax1 = fig.add_subplot(gs[0, :])
    ax1.axis('tight')
    ax1.axis('off')
    
    summary_data = [
        ['Metric', 'Aligned Score', 'Mean Unaligned', 'Difference'],
        ['Mean', f"{df['aligned_score'].mean():.4f}", f"{df['mean_unaligned_score'].mean():.4f}", 
         f"{df['score_difference_mean'].mean():.4f}"],
        ['Median', f"{df['aligned_score'].median():.4f}", f"{df['mean_unaligned_score'].median():.4f}", 
         f"{df['score_difference_mean'].median():.4f}"],
        ['Std Dev', f"{df['aligned_score'].std():.4f}", f"{df['mean_unaligned_score'].std():.4f}", 
         f"{df['score_difference_mean'].std():.4f}"],
        ['Min', f"{df['aligned_score'].min():.4f}", f"{df['mean_unaligned_score'].min():.4f}", 
         f"{df['score_difference_mean'].min():.4f}"],
        ['Max', f"{df['aligned_score'].max():.4f}", f"{df['mean_unaligned_score'].max():.4f}", 
         f"{df['score_difference_mean'].max():.4f}"],
    ]
    
    table = ax1.table(cellText=summary_data, cellLoc='center', loc='center',
                     colWidths=[0.25, 0.25, 0.25, 0.25])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2)
    
    # Style header row
    for i in range(4):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Alternate row colors
    for i in range(1, len(summary_data)):
        for j in range(4):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f0f0f0')
    
    ax1.set_title('Summary Statistics', fontsize=14, fontweight='bold', pad=20)
    
    # T-test results
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.axis('off')
    
    t_stat, p_value = stats.ttest_rel(df['aligned_score'], df['mean_unaligned_score'])
    
    test_text = f"""
    Paired T-Test Results:
    
    H₀: Aligned and Unaligned scores are equal
    H₁: Aligned and Unaligned scores differ
    
    t-statistic: {t_stat:.4f}
    p-value: {p_value:.4e}
    
    Conclusion: {'REJECT' if p_value < 0.05 else 'FAIL TO REJECT'} H₀ (α=0.05)
    
    Effect Size (Cohen's d): {(df['aligned_score'].mean() - df['mean_unaligned_score'].mean()) / df['score_difference_mean'].std():.4f}
    """
    
    ax2.text(0.1, 0.5, test_text, fontsize=11, verticalalignment='center',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax2.set_title('Statistical Test', fontsize=12, fontweight='bold')
    
    # Performance metrics
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axis('off')
    
    metrics_text = f"""
    Performance Metrics:
    
    Cases where Aligned > Unaligned: {(df['score_difference_mean'] > 0).sum()} ({positive_pct:.1f}%)
    Cases where Aligned < Unaligned: {(df['score_difference_mean'] < 0).sum()} ({negative_pct:.1f}%)
    Cases where Aligned = Unaligned: {(df['score_difference_mean'] == 0).sum()} ({zero_pct:.1f}%)
    
    Mean Sample Variability (Std): {df['unaligned_score_std'].mean():.4f}
    Max Sample Variability: {df['unaligned_score_std'].max():.4f}
    
    Pearson Correlation (Aligned vs Unaligned): {correlation:.4f}
    """
    
    ax3.text(0.1, 0.5, metrics_text, fontsize=11, verticalalignment='center',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    ax3.set_title('Performance Metrics', fontsize=12, fontweight='bold')
    
    # Q-Q plot for normality check
    ax4 = fig.add_subplot(gs[2, 0])
    stats.probplot(df['score_difference_mean'], dist="norm", plot=ax4)
    ax4.set_title('Q-Q Plot (Normality Check for Differences)', fontsize=12, fontweight='bold')
    ax4.grid(alpha=0.3)
    
    # Heatmap of correlation between samples
    ax5 = fig.add_subplot(gs[2, 1])
    corr_matrix = df[score_cols].corr()
    sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm', center=0, 
                square=True, ax=ax5, cbar_kws={'shrink': 0.8})
    ax5.set_title('Correlation Between Random Samples', fontsize=12, fontweight='bold')
    
    plt.savefig(f'{output_dir}/06_statistical_summary.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Created statistical summary dashboard")
    
    # ============================================================================
    # 7. Individual Sample Comparison
    # ============================================================================
    fig, axes = plt.subplots(n_samples, 1, figsize=(14, 4*n_samples))
    if n_samples == 1:
        axes = [axes]
    fig.suptitle('Aligned vs Individual Unaligned Samples', fontsize=16, fontweight='bold')
    
    for i in range(n_samples):
        score_col = f'unaligned_score_{i+1}'
        diff_col = f'score_difference_{i+1}'
        
        axes[i].scatter(df[score_col], df['aligned_score'], alpha=0.5, s=30, color=f'C{i}')
        
        # Add diagonal line
        min_val = min(df[score_col].min(), df['aligned_score'].min())
        max_val = max(df[score_col].max(), df['aligned_score'].max())
        axes[i].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, alpha=0.5, label='y=x')
        
        # Calculate correlation for this sample
        sample_corr = df['aligned_score'].corr(df[score_col])
        
        axes[i].set_xlabel(f'Unaligned Score (Sample {i+1})')
        axes[i].set_ylabel('Aligned Score')
        axes[i].set_title(f'Sample {i+1}: Correlation = {sample_corr:.3f}, Mean Diff = {df[diff_col].mean():.4f}')
        axes[i].legend()
        axes[i].grid(alpha=0.3)
        axes[i].set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/07_individual_sample_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Created individual sample comparison plot")
    
    # ============================================================================
    # 8. Error Analysis: Cases with Negative Differences
    # ============================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Error Analysis: Cases Where Unaligned Scored Higher', fontsize=16, fontweight='bold')
    
    negative_cases = df[df['score_difference_mean'] < 0]
    
    if len(negative_cases) > 0:
        # Distribution of negative differences
        axes[0, 0].hist(negative_cases['score_difference_mean'], bins=20, color='darkred', alpha=0.7, edgecolor='black')
        axes[0, 0].set_xlabel('Score Difference (Negative)')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title(f'Distribution of Negative Differences (n={len(negative_cases)})')
        axes[0, 0].grid(alpha=0.3)
        
        # Aligned scores for negative cases
        axes[0, 1].hist(negative_cases['aligned_score'], bins=20, color='darkgreen', alpha=0.7, edgecolor='black')
        axes[0, 1].axvline(negative_cases['aligned_score'].mean(), color='red', linestyle='--', linewidth=2,
                          label=f"Mean: {negative_cases['aligned_score'].mean():.3f}")
        axes[0, 1].set_xlabel('Aligned Score')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Aligned Scores for Error Cases')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)
        
        # Scatter of error cases
        axes[1, 0].scatter(negative_cases['mean_unaligned_score'], negative_cases['aligned_score'], 
                          alpha=0.6, s=50, color='darkred', edgecolor='black')
        min_val = min(negative_cases['mean_unaligned_score'].min(), negative_cases['aligned_score'].min())
        max_val = max(negative_cases['mean_unaligned_score'].max(), negative_cases['aligned_score'].max())
        axes[1, 0].plot([min_val, max_val], [min_val, max_val], 'b--', linewidth=2, alpha=0.7, label='y=x')
        axes[1, 0].set_xlabel('Mean Unaligned Score')
        axes[1, 0].set_ylabel('Aligned Score')
        axes[1, 0].set_title('Error Cases: Aligned vs Mean Unaligned')
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.3)
        
        # Variability in error cases
        axes[1, 1].scatter(negative_cases['score_difference_mean'], negative_cases['unaligned_score_std'],
                          alpha=0.6, s=50, color='purple', edgecolor='black')
        axes[1, 1].set_xlabel('Score Difference (Negative)')
        axes[1, 1].set_ylabel('Sample Std Dev')
        axes[1, 1].set_title('Error Magnitude vs Sample Variability')
        axes[1, 1].grid(alpha=0.3)
    else:
        for ax in axes.flat:
            ax.text(0.5, 0.5, 'No cases with negative differences found!', 
                   ha='center', va='center', fontsize=14, color='green', fontweight='bold')
            ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/08_error_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Created error analysis plot")
    
    # ============================================================================
    # Print Summary Report
    # ============================================================================
    print("\n" + "="*80)
    print("VISUALIZATION SUMMARY")
    print("="*80)
    print(f"\nTotal cases analyzed: {len(df)}")
    print(f"Random samples per case: {n_samples}")
    print(f"\nKey Findings:")
    print(f"  • Mean aligned score: {df['aligned_score'].mean():.4f} (±{df['aligned_score'].std():.4f})")
    print(f"  • Mean unaligned score: {df['mean_unaligned_score'].mean():.4f} (±{df['mean_unaligned_score'].std():.4f})")
    print(f"  • Mean difference: {df['score_difference_mean'].mean():.4f} (±{df['score_difference_mean'].std():.4f})")
    print(f"  • Correlation (aligned vs unaligned): {correlation:.4f}")
    print(f"  • Cases with aligned > unaligned: {positive_pct:.1f}%")
    print(f"  • Cases with aligned < unaligned: {negative_pct:.1f}%")
    print(f"  • Mean sample variability: {df['unaligned_score_std'].mean():.4f}")
    print(f"  • T-test p-value: {p_value:.4e}")
    print(f"\nAll visualizations saved to: {output_dir}/")
    print("="*80)

if __name__ == "__main__":
    create_visualizations(
        csv_path='bart_scores_evaluation.csv',
        output_dir='visualizations'
    )