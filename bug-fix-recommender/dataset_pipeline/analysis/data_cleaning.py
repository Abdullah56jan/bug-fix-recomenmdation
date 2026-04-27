"""
Clean dataset by removing duplicates and low-quality pairs.
"""

import sqlite3
import pandas as pd
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataCleaner:
    """Remove low-quality pairs from dataset."""
    
    def __init__(self, db_path="dataset_pipeline/data/metadata.db"):
        """Initialize cleaner."""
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
                c.message as commit_message,
                r.full_name as repository
            FROM bug_fix_pairs bp
            JOIN commits c ON bp.commit_id = c.id
            JOIN repositories r ON c.repo_id = r.id
        """, self.conn)
        
        logger.info(f"Loaded {len(self.df)} pairs")
        self.original_count = len(self.df)
    
    def remove_duplicates(self):
        """Remove exact duplicate pairs."""
        logger.info("\nRemoving exact duplicates...")
        
        before = len(self.df)
        self.df = self.df.drop_duplicates(subset=['buggy_code', 'fixed_code'], keep='first')
        after = len(self.df)
        
        removed = before - after
        logger.info(f"  Removed {removed} duplicate pairs")
        logger.info(f"  Remaining: {after} pairs")
        
        return removed
    
    def remove_whitespace_only(self):
        """Remove pairs with only whitespace changes."""
        logger.info("\nRemoving whitespace-only changes...")
        
        def is_whitespace_only(row):
            buggy = row['buggy_code'].replace(' ', '').replace('\n', '').replace('\t', '')
            fixed = row['fixed_code'].replace(' ', '').replace('\n', '').replace('\t', '')
            return buggy == fixed
        
        before = len(self.df)
        mask = ~self.df.apply(is_whitespace_only, axis=1)
        self.df = self.df[mask]
        after = len(self.df)
        
        removed = before - after
        logger.info(f"  Removed {removed} whitespace-only pairs")
        logger.info(f"  Remaining: {after} pairs")
        
        return removed
    
    def remove_very_large(self, max_lines=100):
        """Remove very large changes (likely refactors)."""
        logger.info(f"\nRemoving changes larger than {max_lines} lines...")
        
        before = len(self.df)
        self.df = self.df[self.df['lines_changed'] <= max_lines]
        after = len(self.df)
        
        removed = before - after
        logger.info(f"  Removed {removed} very large pairs")
        logger.info(f"  Remaining: {after} pairs")
        
        return removed
    
    def remove_empty_code(self):
        """Remove pairs with empty buggy or fixed code."""
        logger.info("\nRemoving pairs with empty code...")
        
        before = len(self.df)
        self.df = self.df[
            (self.df['buggy_code'].str.strip() != '') & 
            (self.df['fixed_code'].str.strip() != '')
        ]
        after = len(self.df)
        
        removed = before - after
        logger.info(f"  Removed {removed} empty code pairs")
        logger.info(f"  Remaining: {after} pairs")
        
        return removed
    
    def save_clean_dataset(self, output_path="dataset_pipeline/data/pairs/bug_fix_pairs_clean.parquet"):
        """Save cleaned dataset to file."""
        logger.info(f"\nSaving cleaned dataset to {output_path}...")
        
        # Get full data from database for remaining IDs
        clean_ids = tuple(self.df['id'].tolist())
        
        query = f"""
            SELECT 
                bp.id as pair_id,
                r.full_name as repository,
                c.commit_sha,
                c.message as commit_message,
                bp.file_path,
                bp.buggy_code,
                bp.fixed_code,
                bp.diff_context,
                bp.lines_changed,
                bp.bug_type,
                c.date as commit_date,
                r.stars,
                r.language
            FROM bug_fix_pairs bp
            JOIN commits c ON bp.commit_id = c.id
            JOIN repositories r ON c.repo_id = r.id
            WHERE bp.id IN {clean_ids}
            ORDER BY r.stars DESC, bp.id
        """
        
        clean_df = pd.read_sql_query(query, self.conn)
        
        # Save as Parquet
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        clean_df.to_parquet(output_path, index=False, compression='snappy')
        
        # Also save as CSV
        csv_path = output_path.replace('.parquet', '.csv')
        clean_df.to_csv(csv_path, index=False)
        
        logger.info(f"  Saved {len(clean_df)} pairs to:")
        logger.info(f"    - {output_path}")
        logger.info(f"    - {csv_path}")
        
        return clean_df
    
    def clean_all(self):
        """Run all cleaning steps."""
        logger.info("="*60)
        logger.info("CLEANING DATASET")
        logger.info("="*60)
        logger.info(f"Original dataset: {self.original_count} pairs")
        
        # Run cleaning steps
        self.remove_empty_code()
        self.remove_duplicates()
        self.remove_whitespace_only()
        self.remove_very_large()
        
        # Save cleaned dataset
        clean_df = self.save_clean_dataset()
        
        # Summary
        logger.info("\n" + "="*60)
        logger.info("CLEANING SUMMARY")
        logger.info("="*60)
        logger.info(f"Original pairs: {self.original_count}")
        logger.info(f"Clean pairs: {len(clean_df)}")
        logger.info(f"Removed: {self.original_count - len(clean_df)} ({(self.original_count - len(clean_df))/self.original_count*100:.1f}%)")
        logger.info(f"Retention rate: {len(clean_df)/self.original_count*100:.1f}%")
        logger.info("="*60)
        
        return clean_df
    
    def close(self):
        """Close database connection."""
        self.conn.close()


if __name__ == "__main__":
    cleaner = DataCleaner()
    clean_df = cleaner.clean_all()
    cleaner.close()
    
    print("\n✅ Dataset cleaned successfully!")
    print(f"Clean dataset: {len(clean_df)} pairs")
    print("Files saved:")
    print("  - dataset_pipeline/data/pairs/bug_fix_pairs_clean.parquet")
    print("  - dataset_pipeline/data/pairs/bug_fix_pairs_clean.csv")