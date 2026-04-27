"""
Dataset quality analysis - inspect bug-fix pairs for issues.
"""

import sqlite3
import pandas as pd
from pathlib import Path
import re
from collections import Counter
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataQualityAnalyzer:
    """Analyze quality of bug-fix pairs dataset."""
    
    def __init__(self, db_path="dataset_pipeline/data/metadata.db"):
        """Initialize analyzer with database connection."""
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        
        # Load data
        logger.info("Loading dataset...")
        self.df = pd.read_sql_query("""
            SELECT 
                bp.id,
                bp.buggy_code,
                bp.fixed_code,
                bp.file_path,
                bp.lines_changed,
                bp.diff_context,
                c.message as commit_message,
                r.full_name as repository,
                r.stars
            FROM bug_fix_pairs bp
            JOIN commits c ON bp.commit_id = c.id
            JOIN repositories r ON c.repo_id = r.id
        """, self.conn)
        
        logger.info(f"Loaded {len(self.df)} bug-fix pairs")
    
    def check_duplicates(self):
        """
        Check for duplicate pairs.
        
        Why this matters:
        - Exact duplicates inflate dataset size
        - Near-duplicates cause overfitting
        - Need to identify and remove
        """
        logger.info("\n" + "="*60)
        logger.info("DUPLICATE ANALYSIS")
        logger.info("="*60)
        
        # Check exact duplicates (same buggy + fixed code)
        exact_dupes = self.df.duplicated(subset=['buggy_code', 'fixed_code'], keep=False)
        n_exact = exact_dupes.sum()
        
        logger.info(f"Exact duplicates: {n_exact} ({n_exact/len(self.df)*100:.1f}%)")
        
        if n_exact > 0:
            # Show examples
            dupe_examples = self.df[exact_dupes].head(5)[['repository', 'file_path', 'buggy_code']]
            logger.info("\nExample duplicates:")
            for idx, row in dupe_examples.iterrows():
                logger.info(f"  {row['repository']}/{row['file_path']}")
                logger.info(f"    Code: {row['buggy_code'][:50]}...")
        
        # Check near-duplicates (same file, different commits)
        file_dupes = self.df.groupby('file_path').size()
        logger.info(f"\nFiles with multiple fixes: {(file_dupes > 1).sum()}")
        logger.info(f"Max fixes per file: {file_dupes.max()}")
        
        # Files with most fixes
        logger.info("\nTop 5 files by number of fixes:")
        for file_path, count in file_dupes.nlargest(5).items():
            logger.info(f"  {file_path}: {count} fixes")
        
        return {
            'exact_duplicates': n_exact,
            'exact_duplicate_pct': n_exact/len(self.df)*100,
            'multi_fix_files': (file_dupes > 1).sum()
        }
    
    def analyze_code_characteristics(self):
        """
        Analyze code characteristics.
        
        Metrics:
        - Length distribution (tokens, lines, characters)
        - Complexity indicators
        - Language patterns
        """
        logger.info("\n" + "="*60)
        logger.info("CODE CHARACTERISTICS")
        logger.info("="*60)
        
        # Length metrics
        self.df['buggy_len'] = self.df['buggy_code'].str.len()
        self.df['fixed_len'] = self.df['fixed_code'].str.len()
        self.df['buggy_lines'] = self.df['buggy_code'].str.count('\n') + 1
        self.df['fixed_lines'] = self.df['fixed_code'].str.count('\n') + 1
        
        logger.info("\nBuggy Code Statistics:")
        logger.info(f"  Avg length: {self.df['buggy_len'].mean():.0f} chars")
        logger.info(f"  Avg lines: {self.df['buggy_lines'].mean():.1f}")
        logger.info(f"  Min lines: {self.df['buggy_lines'].min()}")
        logger.info(f"  Max lines: {self.df['buggy_lines'].max()}")
        logger.info(f"  Median lines: {self.df['buggy_lines'].median():.0f}")
        
        logger.info("\nFixed Code Statistics:")
        logger.info(f"  Avg length: {self.df['fixed_len'].mean():.0f} chars")
        logger.info(f"  Avg lines: {self.df['fixed_lines'].mean():.1f}")
        
        # Size distribution
        logger.info("\nPair Size Distribution:")
        bins = [0, 5, 10, 20, 50, 100, 1000]
        labels = ['1-5', '6-10', '11-20', '21-50', '51-100', '100+']
        size_dist = pd.cut(self.df['lines_changed'], bins=bins, labels=labels).value_counts()
        
        for label, count in size_dist.items():
            pct = count / len(self.df) * 100
            logger.info(f"  {label} lines: {count} pairs ({pct:.1f}%)")
        
        return {
            'avg_buggy_lines': self.df['buggy_lines'].mean(),
            'avg_fixed_lines': self.df['fixed_lines'].mean(),
            'median_lines_changed': self.df['lines_changed'].median()
        }
    
    def identify_bug_patterns(self):
        """
        Identify common bug patterns from code changes.
        
        Patterns to detect:
        - Null checks added
        - Operator changes (==, =, !=)
        - Exception handling added
        - Variable renames
        - Condition changes
        """
        logger.info("\n" + "="*60)
        logger.info("BUG PATTERN ANALYSIS")
        logger.info("="*60)
        
        patterns = {
            'null_check_added': 0,
            'exception_handling_added': 0,
            'operator_changed': 0,
            'condition_changed': 0,
            'return_changed': 0,
            'variable_renamed': 0
        }
        
        for idx, row in self.df.iterrows():
            buggy = row['buggy_code'].lower()
            fixed = row['fixed_code'].lower()
            
            # Null check added
            if 'null' in fixed and 'null' not in buggy:
                patterns['null_check_added'] += 1
            
            # Exception handling added
            if ('try' in fixed or 'catch' in fixed) and 'try' not in buggy:
                patterns['exception_handling_added'] += 1
            
            # Operator changes
            if ('==' in buggy and '=' in fixed and '==' not in fixed) or \
               ('=' in buggy and '==' in fixed and '=' not in buggy):
                patterns['operator_changed'] += 1
            
            # Condition changes
            if ('if' in buggy and 'if' in fixed) and buggy.count('if') == fixed.count('if'):
                if buggy.replace(' ', '') != fixed.replace(' ', ''):
                    patterns['condition_changed'] += 1
            
            # Return statement changes
            if 'return' in buggy and 'return' in fixed:
                if buggy.replace(' ', '') != fixed.replace(' ', ''):
                    patterns['return_changed'] += 1
        
        logger.info("\nDetected Patterns:")
        total = len(self.df)
        for pattern, count in sorted(patterns.items(), key=lambda x: x[1], reverse=True):
            pct = count / total * 100
            logger.info(f"  {pattern.replace('_', ' ').title()}: {count} ({pct:.1f}%)")
        
        return patterns
    
    def analyze_commit_messages(self):
        """
        Analyze commit messages to understand bug types.
        
        Keywords to track:
        - fix, bug, error, issue, correct, patch
        - NPE, NullPointerException
        - crash, hang, deadlock
        - memory leak, resource leak
        """
        logger.info("\n" + "="*60)
        logger.info("COMMIT MESSAGE ANALYSIS")
        logger.info("="*60)
        
        # Extract keywords
        keywords = {
            'npe': r'\b(npe|nullpointer|null pointer)\b',
            'crash': r'\b(crash|crashes|crashed)\b',
            'memory': r'\b(memory leak|memleak|oom|out of memory)\b',
            'exception': r'\b(exception|throw|throws)\b',
            'concurrency': r'\b(deadlock|race condition|thread|concurrent)\b',
            'resource_leak': r'\b(resource leak|close|cleanup)\b',
            'logic_error': r'\b(wrong|incorrect|invalid|missing)\b',
            'performance': r'\b(slow|performance|optimize|efficient)\b'
        }
        
        keyword_counts = Counter()
        
        for message in self.df['commit_message']:
            message_lower = message.lower()
            for keyword, pattern in keywords.items():
                if re.search(pattern, message_lower):
                    keyword_counts[keyword] += 1
        
        logger.info("\nBug Types (from commit messages):")
        for keyword, count in keyword_counts.most_common():
            pct = count / len(self.df) * 100
            logger.info(f"  {keyword.replace('_', ' ').title()}: {count} ({pct:.1f}%)")
        
        return dict(keyword_counts)
    
    def check_quality_issues(self):
        """
        Check for quality issues that need filtering.
        
        Issues to detect:
        - Empty code
        - Only whitespace changes
        - Very large changes (likely refactors)
        - Non-Java code accidentally included
        """
        logger.info("\n" + "="*60)
        logger.info("QUALITY ISSUES")
        logger.info("="*60)
        
        issues = {
            'empty_buggy': 0,
            'empty_fixed': 0,
            'whitespace_only': 0,
            'very_large': 0,
            'non_java': 0
        }
        
        for idx, row in self.df.iterrows():
            buggy = row['buggy_code'].strip()
            fixed = row['fixed_code'].strip()
            
            # Empty code
            if not buggy:
                issues['empty_buggy'] += 1
            if not fixed:
                issues['empty_fixed'] += 1
            
            # Whitespace only changes
            if buggy.replace(' ', '').replace('\n', '').replace('\t', '') == \
               fixed.replace(' ', '').replace('\n', '').replace('\t', ''):
                issues['whitespace_only'] += 1
            
            # Very large (likely refactor, not bug fix)
            if row['lines_changed'] > 100:
                issues['very_large'] += 1
            
            # Non-Java (check file extension)
            if not row['file_path'].endswith('.java'):
                issues['non_java'] += 1
        
        logger.info("\nQuality Issues Found:")
        total = len(self.df)
        for issue, count in issues.items():
            pct = count / total * 100
            logger.info(f"  {issue.replace('_', ' ').title()}: {count} ({pct:.1f}%)")
        
        # Recommend filtering
        total_issues = sum(issues.values())
        logger.info(f"\nTotal pairs with issues: {total_issues} ({total_issues/total*100:.1f}%)")
        logger.info(f"Recommended to filter: {total_issues} pairs")
        logger.info(f"Clean dataset size: {total - total_issues} pairs")
        
        return issues
    
    def generate_report(self, output_path="dataset_pipeline/analysis/quality_report.txt"):
        """Generate comprehensive quality report."""
        
        logger.info("\n" + "="*60)
        logger.info("GENERATING COMPREHENSIVE REPORT")
        logger.info("="*60)
        
        # Run all analyses
        dup_stats = self.check_duplicates()
        code_stats = self.analyze_code_characteristics()
        patterns = self.identify_bug_patterns()
        commit_stats = self.analyze_commit_messages()
        issues = self.check_quality_issues()
        
        # Save to file
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("="*60 + "\n")
            f.write("BUG-FIX DATASET QUALITY REPORT\n")
            f.write("="*60 + "\n\n")
            
            f.write(f"Total Pairs: {len(self.df)}\n")
            f.write(f"Unique Repositories: {self.df['repository'].nunique()}\n\n")
            
            f.write("DUPLICATES:\n")
            for key, val in dup_stats.items():
                f.write(f"  {key}: {val}\n")
            
            f.write("\nCODE STATISTICS:\n")
            for key, val in code_stats.items():
                f.write(f"  {key}: {val:.2f}\n")
            
            f.write("\nBUG PATTERNS:\n")
            for key, val in patterns.items():
                f.write(f"  {key}: {val}\n")
            
            f.write("\nCOMMIT MESSAGE KEYWORDS:\n")
            for key, val in commit_stats.items():
                f.write(f"  {key}: {val}\n")
            
            f.write("\nQUALITY ISSUES:\n")
            for key, val in issues.items():
                f.write(f"  {key}: {val}\n")
            
            total_issues = sum(issues.values())
            f.write(f"\nRECOMMENDATION:\n")
            f.write(f"  Filter {total_issues} low-quality pairs\n")
            f.write(f"  Resulting clean dataset: {len(self.df) - total_issues} pairs\n")
        
        logger.info(f"\nReport saved to: {output_path}")
        
        return {
            'duplicates': dup_stats,
            'code_stats': code_stats,
            'patterns': patterns,
            'commit_stats': commit_stats,
            'issues': issues
        }
    
    def close(self):
        """Close database connection."""
        self.conn.close()


if __name__ == "__main__":
    analyzer = DataQualityAnalyzer()
    report = analyzer.generate_report()
    analyzer.close()
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)
    print("Check dataset_pipeline/analysis/quality_report.txt for details")