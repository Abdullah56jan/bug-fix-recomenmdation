"""
Export bug-fix pairs to training-ready format.
"""

import sqlite3
import pandas as pd
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def export_to_parquet():
    """Export bug-fix pairs to Parquet format for ML training."""
    
    # Connect to database
    db_path = "dataset_pipeline/data/metadata.db"
    conn = sqlite3.connect(db_path)
    
    # Query all pairs with metadata
    query = """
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
        ORDER BY r.stars DESC, bp.id
    """
    
    logger.info("Loading bug-fix pairs from database...")
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    logger.info(f"Loaded {len(df)} bug-fix pairs")
    
    # Create output directory
    output_dir = Path("dataset_pipeline/data/pairs")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save as Parquet (efficient binary format)
    parquet_path = output_dir / "bug_fix_pairs.parquet"
    df.to_parquet(parquet_path, index=False, compression='snappy')
    logger.info(f"Saved to: {parquet_path}")
    
    # Also save as CSV for inspection
    csv_path = output_dir / "bug_fix_pairs.csv"
    df.to_csv(csv_path, index=False)
    logger.info(f"Saved to: {csv_path}")
    
    # Save statistics
    stats = {
        'total_pairs': len(df),
        'unique_repos': df['repository'].nunique(),
        'avg_lines_changed': df['lines_changed'].mean(),
        'date_range': f"{df['commit_date'].min()} to {df['commit_date'].max()}",
        'languages': df['language'].value_counts().to_dict()
    }
    
    stats_path = output_dir / "dataset_stats.txt"
    with open(stats_path, 'w') as f:
        for key, value in stats.items():
            f.write(f"{key}: {value}\n")
    
    logger.info(f"Statistics saved to: {stats_path}")
    
    # Print summary
    print("\n" + "="*60)
    print("DATASET EXPORT COMPLETE")
    print("="*60)
    print(f"Total pairs: {len(df):,}")
    print(f"Unique repositories: {df['repository'].nunique()}")
    print(f"Average lines changed per fix: {df['lines_changed'].mean():.1f}")
    print(f"File size: {parquet_path.stat().st_size / (1024*1024):.1f} MB")
    print(f"\nFiles created:")
    print(f"  - {parquet_path} (for ML training)")
    print(f"  - {csv_path} (for inspection)")
    print(f"  - {stats_path} (statistics)")
    print("="*60)

if __name__ == "__main__":
    export_to_parquet()