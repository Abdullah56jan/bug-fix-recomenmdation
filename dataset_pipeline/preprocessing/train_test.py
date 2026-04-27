"""
Split dataset into train/validation/test sets.
Uses stratified split by repository to prevent data leakage.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
import logging
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatasetSplitter:
    """
    Split dataset with stratification.
    
    Strategy:
    - 80% train, 10% validation, 10% test
    - Stratify by repository (no repo in multiple splits)
    - Ensures model generalizes to new codebases
    """
    
    def __init__(
        self,
        data_path="dataset_pipeline/data/preprocessed/tokenized_pairs.parquet",
        output_dir="dataset_pipeline/data/preprocessed"
    ):
        """Initialize splitter."""
        self.data_path = Path(data_path)
        self.output_dir = Path(output_dir)
        
        logger.info(f"Loading tokenized data from {data_path}...")
        self.df = pd.read_parquet(data_path)
        logger.info(f"Loaded {len(self.df)} tokenized pairs")
    
    def split_by_repository(self, train_size=0.8, val_size=0.1, test_size=0.1, random_seed=42):
        """
        Split data by repository to prevent leakage.
        
        Why this matters:
        - If repo A is in train AND test, model memorizes that codebase
        - Real use case: model sees NEW codebases it hasn't trained on
        - Stratified split ensures no repository appears in multiple splits
        
        Args:
            train_size: Proportion for training (0.8 = 80%)
            val_size: Proportion for validation (0.1 = 10%)
            test_size: Proportion for test (0.1 = 10%)
            random_seed: For reproducibility
        """
        logger.info("\n" + "="*60)
        logger.info("SPLITTING DATASET BY REPOSITORY")
        logger.info("="*60)
        
        # Get unique repositories
        repos = self.df['repository'].unique()
        logger.info(f"Total unique repositories: {len(repos)}")
        
        # Count pairs per repository
        repo_counts = self.df.groupby('repository').size().sort_values(ascending=False)
        logger.info(f"Avg pairs per repo: {repo_counts.mean():.1f}")
        logger.info(f"Median pairs per repo: {repo_counts.median():.0f}")
        logger.info(f"Max pairs from one repo: {repo_counts.max()}")
        
        # First split: train vs (val + test)
        train_repos, temp_repos = train_test_split(
            repos,
            train_size=train_size,
            random_state=random_seed
        )
        
        # Second split: val vs test
        val_repos, test_repos = train_test_split(
            temp_repos,
            train_size=val_size/(val_size + test_size),  # Split remaining proportionally
            random_state=random_seed
        )
        
        logger.info(f"\nRepository split:")
        logger.info(f"  Train: {len(train_repos)} repos ({len(train_repos)/len(repos)*100:.1f}%)")
        logger.info(f"  Val:   {len(val_repos)} repos ({len(val_repos)/len(repos)*100:.1f}%)")
        logger.info(f"  Test:  {len(test_repos)} repos ({len(test_repos)/len(repos)*100:.1f}%)")
        
        # Split dataframe by repositories
        train_df = self.df[self.df['repository'].isin(train_repos)]
        val_df = self.df[self.df['repository'].isin(val_repos)]
        test_df = self.df[self.df['repository'].isin(test_repos)]
        
        logger.info(f"\nPair split:")
        logger.info(f"  Train: {len(train_df)} pairs ({len(train_df)/len(self.df)*100:.1f}%)")
        logger.info(f"  Val:   {len(val_df)} pairs ({len(val_df)/len(self.df)*100:.1f}%)")
        logger.info(f"  Test:  {len(test_df)} pairs ({len(test_df)/len(self.df)*100:.1f}%)")
        
        return train_df, val_df, test_df
    
    def save_splits(self, train_df, val_df, test_df):
        """Save train/val/test splits to files."""
        logger.info("\n" + "="*60)
        logger.info("SAVING SPLITS")
        logger.info("="*60)
        
        # Save as Parquet (efficient binary format)
        train_path = self.output_dir / "train.parquet"
        val_path = self.output_dir / "val.parquet"
        test_path = self.output_dir / "test.parquet"
        
        train_df.to_parquet(train_path, index=False)
        val_df.to_parquet(val_path, index=False)
        test_df.to_parquet(test_path, index=False)
        
        logger.info(f"Saved train set: {train_path} ({len(train_df)} pairs)")
        logger.info(f"Saved val set:   {val_path} ({len(val_df)} pairs)")
        logger.info(f"Saved test set:  {test_path} ({len(test_df)} pairs)")
        
        # Save split metadata
        metadata = {
            'total_pairs': len(self.df),
            'train_pairs': len(train_df),
            'val_pairs': len(val_df),
            'test_pairs': len(test_df),
            'train_repos': train_df['repository'].nunique(),
            'val_repos': val_df['repository'].nunique(),
            'test_repos': test_df['repository'].nunique(),
            'split_strategy': 'stratified_by_repository',
            'random_seed': 42
        }
        
        metadata_path = self.output_dir / "split_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Saved metadata: {metadata_path}")
        
        return metadata
    
    def verify_no_leakage(self, train_df, val_df, test_df):
        """Verify no repositories appear in multiple splits."""
        logger.info("\n" + "="*60)
        logger.info("VERIFYING NO DATA LEAKAGE")
        logger.info("="*60)
        
        train_repos = set(train_df['repository'].unique())
        val_repos = set(val_df['repository'].unique())
        test_repos = set(test_df['repository'].unique())
        
        # Check for overlaps
        train_val_overlap = train_repos & val_repos
        train_test_overlap = train_repos & test_repos
        val_test_overlap = val_repos & test_repos
        
        if train_val_overlap or train_test_overlap or val_test_overlap:
            logger.error("⚠️  DATA LEAKAGE DETECTED!")
            logger.error(f"  Train-Val overlap: {len(train_val_overlap)} repos")
            logger.error(f"  Train-Test overlap: {len(train_test_overlap)} repos")
            logger.error(f"  Val-Test overlap: {len(val_test_overlap)} repos")
            return False
        else:
            logger.info("✅ No data leakage - all splits are clean!")
            logger.info(f"  Train repos: {len(train_repos)}")
            logger.info(f"  Val repos: {len(val_repos)}")
            logger.info(f"  Test repos: {len(test_repos)}")
            logger.info(f"  Total unique: {len(train_repos | val_repos | test_repos)}")
            return True
    
    def generate_statistics(self, train_df, val_df, test_df):
        """Generate detailed statistics about the splits."""
        logger.info("\n" + "="*60)
        logger.info("SPLIT STATISTICS")
        logger.info("="*60)
        
        stats = {}
        
        for name, df in [('Train', train_df), ('Val', val_df), ('Test', test_df)]:
            stats[name] = {
                'pairs': len(df),
                'repositories': df['repository'].nunique(),
                'avg_buggy_length': df['buggy_length'].mean(),
                'avg_fixed_length': df['fixed_length'].mean(),
                'avg_lines_changed': df['lines_changed'].mean()
            }
            
            logger.info(f"\n{name} Set:")
            logger.info(f"  Pairs: {stats[name]['pairs']}")
            logger.info(f"  Repositories: {stats[name]['repositories']}")
            logger.info(f"  Avg buggy length: {stats[name]['avg_buggy_length']:.1f} tokens")
            logger.info(f"  Avg fixed length: {stats[name]['avg_fixed_length']:.1f} tokens")
            logger.info(f"  Avg lines changed: {stats[name]['avg_lines_changed']:.1f}")
        
        # Save to file
        stats_path = self.output_dir / "split_statistics.txt"
        with open(stats_path, 'w') as f:
            f.write("="*60 + "\n")
            f.write("TRAIN/VAL/TEST SPLIT STATISTICS\n")
            f.write("="*60 + "\n\n")
            
            for name, s in stats.items():
                f.write(f"{name} Set:\n")
                for key, value in s.items():
                    f.write(f"  {key}: {value}\n")
                f.write("\n")
        
        logger.info(f"\nStatistics saved to: {stats_path}")
        
        return stats
    
    def split_and_save(self):
        """Main function: split and save all data."""
        # Split by repository
        train_df, val_df, test_df = self.split_by_repository(
            train_size=0.8,
            val_size=0.1,
            test_size=0.1,
            random_seed=42
        )
        
        # Verify no leakage
        is_clean = self.verify_no_leakage(train_df, val_df, test_df)
        
        if not is_clean:
            raise ValueError("Data leakage detected! Cannot proceed.")
        
        # Save splits
        metadata = self.save_splits(train_df, val_df, test_df)
        
        # Generate statistics
        stats = self.generate_statistics(train_df, val_df, test_df)
        
        logger.info("\n" + "="*60)
        logger.info("DATASET SPLIT COMPLETE")
        logger.info("="*60)
        logger.info(f"Total pairs: {len(self.df)}")
        logger.info(f"Train: {len(train_df)} pairs from {train_df['repository'].nunique()} repos")
        logger.info(f"Val:   {len(val_df)} pairs from {val_df['repository'].nunique()} repos")
        logger.info(f"Test:  {len(test_df)} pairs from {test_df['repository'].nunique()} repos")
        logger.info(f"\nAll files saved to: {self.output_dir}")
        
        return train_df, val_df, test_df, metadata, stats


if __name__ == "__main__":
    splitter = DatasetSplitter()
    train_df, val_df, test_df, metadata, stats = splitter.split_and_save()
    
    print("\n" + "="*60)
    print("✅ Dataset ready for CNN training!")
    print("="*60)
    print(f"Training set:   {len(train_df)} pairs")
    print(f"Validation set: {len(val_df)} pairs")
    print(f"Test set:       {len(test_df)} pairs")
    print("\nFiles created:")
    print("  - train.parquet")
    print("  - val.parquet")
    print("  - test.parquet")
    print("  - split_metadata.json")
    print("  - split_statistics.txt")