"""
Generate visualizations of the cleaned dataset.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging
from collections import Counter
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


class DatasetVisualizer:
    """Create visualizations for dataset analysis."""
    
    def __init__(self, data_path="dataset_pipeline/data/pairs/bug_fix_pairs_clean.parquet"):
        """Load cleaned dataset."""
        logger.info(f"Loading cleaned dataset from {data_path}...")
        self.df = pd.read_parquet(data_path)
        logger.info(f"Loaded {len(self.df)} clean pairs")
        
        # Create output directory
        self.output_dir = Path("dataset_pipeline/analysis/figures")
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def plot_lines_changed_distribution(self):
        """Plot distribution of lines changed per bug fix."""
        logger.info("Generating lines changed distribution...")
        
        plt.figure(figsize=(12, 6))
        
        # Histogram
        plt.subplot(1, 2, 1)
        plt.hist(self.df['lines_changed'], bins=50, edgecolor='black', alpha=0.7)
        plt.xlabel('Lines Changed')
        plt.ylabel('Number of Bug Fixes')
        plt.title('Distribution of Lines Changed per Fix')
        plt.axvline(self.df['lines_changed'].median(), color='red', 
                   linestyle='--', label=f'Median: {self.df["lines_changed"].median():.0f}')
        plt.legend()
        
        # Box plot
        plt.subplot(1, 2, 2)
        plt.boxplot(self.df['lines_changed'], vert=True)
        plt.ylabel('Lines Changed')
        plt.title('Box Plot of Lines Changed')
        
        plt.tight_layout()
        output_path = self.output_dir / "lines_changed_distribution.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"  Saved to {output_path}")
        plt.close()
    
    def plot_bug_patterns(self):
        """Plot distribution of bug patterns."""
        logger.info("Analyzing bug patterns...")
        
        patterns = {
            'Null Check Added': 0,
            'Exception Handling': 0,
            'Condition Changed': 0,
            'Return Changed': 0,
            'Operator Changed': 0,
            'Loop Logic': 0,
            'Type Cast': 0,
            'String Handling': 0
        }
        
        for idx, row in self.df.iterrows():
            buggy = row['buggy_code'].lower()
            fixed = row['fixed_code'].lower()
            
            if 'null' in fixed and 'null' not in buggy:
                patterns['Null Check Added'] += 1
            if ('try' in fixed or 'catch' in fixed) and 'try' not in buggy:
                patterns['Exception Handling'] += 1
            if 'if' in buggy and 'if' in fixed:
                patterns['Condition Changed'] += 1
            if 'return' in buggy and 'return' in fixed:
                patterns['Return Changed'] += 1
            if ('==' in buggy and '!=' in fixed) or ('!=' in buggy and '==' in fixed):
                patterns['Operator Changed'] += 1
            if 'for' in buggy or 'while' in buggy:
                patterns['Loop Logic'] += 1
            if 'cast' in fixed or '(' in fixed:
                patterns['Type Cast'] += 1
            if 'string' in buggy or 'string' in fixed:
                patterns['String Handling'] += 1
        
        # Plot
        plt.figure(figsize=(12, 6))
        pattern_names = list(patterns.keys())
        pattern_counts = list(patterns.values())
        
        colors = sns.color_palette("husl", len(pattern_names))
        bars = plt.barh(pattern_names, pattern_counts, color=colors)
        
        # Add percentages
        for i, (name, count) in enumerate(zip(pattern_names, pattern_counts)):
            pct = count / len(self.df) * 100
            plt.text(count, i, f' {count} ({pct:.1f}%)', 
                    va='center', fontsize=10)
        
        plt.xlabel('Number of Occurrences')
        plt.title(f'Bug Pattern Distribution (n={len(self.df)} pairs)')
        plt.tight_layout()
        
        output_path = self.output_dir / "bug_patterns.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"  Saved to {output_path}")
        plt.close()
        
        return patterns
    
    def plot_top_repositories(self, top_n=15):
        """Plot top repositories by number of bug fixes."""
        logger.info(f"Plotting top {top_n} repositories...")
        
        repo_counts = self.df['repository'].value_counts().head(top_n)
        
        plt.figure(figsize=(12, 8))
        colors = sns.color_palette("viridis", len(repo_counts))
        bars = plt.barh(range(len(repo_counts)), repo_counts.values, color=colors)
        
        plt.yticks(range(len(repo_counts)), repo_counts.index, fontsize=10)
        plt.xlabel('Number of Bug-Fix Pairs')
        plt.title(f'Top {top_n} Repositories by Bug-Fix Pairs')
        
        # Add counts
        for i, count in enumerate(repo_counts.values):
            plt.text(count, i, f' {count}', va='center', fontsize=9)
        
        plt.tight_layout()
        output_path = self.output_dir / "top_repositories.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"  Saved to {output_path}")
        plt.close()
    
    def plot_commit_message_keywords(self):
        """Analyze and plot commit message keywords."""
        logger.info("Analyzing commit messages...")
        
        keywords = {
            'NPE/Null': r'\b(npe|null|nullpointer)\b',
            'Exception': r'\b(exception|throw|throws)\b',
            'Crash': r'\b(crash|crashes|crashed)\b',
            'Memory': r'\b(memory|leak|oom)\b',
            'Concurrency': r'\b(thread|deadlock|race|concurrent)\b',
            'Resource Leak': r'\b(close|cleanup|resource)\b',
            'Logic Error': r'\b(wrong|incorrect|invalid)\b',
            'Performance': r'\b(slow|performance|optimize)\b',
            'Security': r'\b(security|vulnerability|exploit)\b',
            'Edge Case': r'\b(edge case|corner case|boundary)\b'
        }
        
        keyword_counts = Counter()
        
        for message in self.df['commit_message']:
            message_lower = message.lower()
            for keyword, pattern in keywords.items():
                if re.search(pattern, message_lower):
                    keyword_counts[keyword] += 1
        
        # Plot
        plt.figure(figsize=(12, 6))
        sorted_keywords = sorted(keyword_counts.items(), key=lambda x: x[1], reverse=True)
        names = [k for k, v in sorted_keywords]
        counts = [v for k, v in sorted_keywords]
        
        colors = sns.color_palette("coolwarm", len(names))
        bars = plt.bar(range(len(names)), counts, color=colors)
        
        plt.xticks(range(len(names)), names, rotation=45, ha='right')
        plt.ylabel('Number of Mentions')
        plt.title('Bug Types from Commit Messages')
        
        # Add percentages
        for i, (name, count) in enumerate(zip(names, counts)):
            pct = count / len(self.df) * 100
            plt.text(i, count, f'{pct:.1f}%', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        output_path = self.output_dir / "commit_keywords.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"  Saved to {output_path}")
        plt.close()
        
        return keyword_counts
    
    def plot_code_length_comparison(self):
        """Compare buggy vs fixed code lengths."""
        logger.info("Comparing buggy vs fixed code lengths...")
        
        # Calculate lengths
        buggy_lens = self.df['buggy_code'].str.len()
        fixed_lens = self.df['fixed_code'].str.len()
        
        plt.figure(figsize=(12, 6))
        
        # Side-by-side histograms
        plt.subplot(1, 2, 1)
        plt.hist([buggy_lens, fixed_lens], bins=50, label=['Buggy', 'Fixed'], 
                alpha=0.7, edgecolor='black')
        plt.xlabel('Code Length (characters)')
        plt.ylabel('Frequency')
        plt.title('Code Length Distribution')
        plt.legend()
        
        # Scatter plot
        plt.subplot(1, 2, 2)
        plt.scatter(buggy_lens, fixed_lens, alpha=0.3, s=20)
        plt.plot([0, max(buggy_lens.max(), fixed_lens.max())], 
                [0, max(buggy_lens.max(), fixed_lens.max())], 
                'r--', label='Equal length')
        plt.xlabel('Buggy Code Length')
        plt.ylabel('Fixed Code Length')
        plt.title('Buggy vs Fixed Code Length')
        plt.legend()
        
        plt.tight_layout()
        output_path = self.output_dir / "code_length_comparison.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"  Saved to {output_path}")
        plt.close()
    
    def plot_repository_stars_distribution(self):
        """Plot distribution of repository stars."""
        logger.info("Plotting repository stars distribution...")
        
        # Get unique repos with their stars
        repo_stars = self.df.groupby('repository')['stars'].first()
        
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.hist(repo_stars, bins=30, edgecolor='black', alpha=0.7)
        plt.xlabel('Repository Stars')
        plt.ylabel('Number of Repositories')
        plt.title('Distribution of Repository Popularity')
        plt.axvline(repo_stars.median(), color='red', linestyle='--', 
                   label=f'Median: {repo_stars.median():.0f}')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.hist(repo_stars, bins=30, edgecolor='black', alpha=0.7, log=True)
        plt.xlabel('Repository Stars')
        plt.ylabel('Number of Repositories (log scale)')
        plt.title('Repository Popularity (Log Scale)')
        
        plt.tight_layout()
        output_path = self.output_dir / "repo_stars_distribution.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"  Saved to {output_path}")
        plt.close()
    
    def generate_summary_stats(self):
        """Generate and save summary statistics."""
        logger.info("Generating summary statistics...")
        
        stats = {
            'Total Pairs': len(self.df),
            'Unique Repositories': self.df['repository'].nunique(),
            'Avg Lines Changed': self.df['lines_changed'].mean(),
            'Median Lines Changed': self.df['lines_changed'].median(),
            'Min Lines Changed': self.df['lines_changed'].min(),
            'Max Lines Changed': self.df['lines_changed'].max(),
            'Avg Buggy Code Length': self.df['buggy_code'].str.len().mean(),
            'Avg Fixed Code Length': self.df['fixed_code'].str.len().mean(),
            'Avg Repository Stars': self.df.groupby('repository')['stars'].first().mean(),
            'Date Range': f"{self.df['commit_date'].min()} to {self.df['commit_date'].max()}"
        }
        
        # Save to file
        stats_path = self.output_dir / "summary_statistics.txt"
        with open(stats_path, 'w') as f:
            f.write("="*60 + "\n")
            f.write("DATASET SUMMARY STATISTICS\n")
            f.write("="*60 + "\n\n")
            for key, value in stats.items():
                f.write(f"{key}: {value}\n")
        
        logger.info(f"  Saved to {stats_path}")
        return stats
    
    def generate_all_visualizations(self):
        """Generate all visualizations."""
        logger.info("\n" + "="*60)
        logger.info("GENERATING VISUALIZATIONS")
        logger.info("="*60)
        
        self.plot_lines_changed_distribution()
        self.plot_bug_patterns()
        self.plot_top_repositories()
        self.plot_commit_message_keywords()
        self.plot_code_length_comparison()
        self.plot_repository_stars_distribution()
        stats = self.generate_summary_stats()
        
        logger.info("\n" + "="*60)
        logger.info("VISUALIZATION COMPLETE")
        logger.info("="*60)
        logger.info(f"All figures saved to: {self.output_dir}")
        logger.info("\nGenerated:")
        logger.info("  - lines_changed_distribution.png")
        logger.info("  - bug_patterns.png")
        logger.info("  - top_repositories.png")
        logger.info("  - commit_keywords.png")
        logger.info("  - code_length_comparison.png")
        logger.info("  - repo_stars_distribution.png")
        logger.info("  - summary_statistics.txt")
        
        return stats


if __name__ == "__main__":
    visualizer = DatasetVisualizer()
    stats = visualizer.generate_all_visualizations()
    
    print("\n" + "="*60)
    print("SUMMARY STATISTICS")
    print("="*60)
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    print("\n✅ Visualizations generated successfully!")
    print(f"Check: dataset_pipeline/analysis/figures/")