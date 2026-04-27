"""
Main entry point for dataset pipeline.
"""
"""
Main entry point for dataset pipeline.
"""

# Add project root to Python path (TEMPORARY FIX)
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
import colorlog
import sys

from dataset_pipeline.modules.repo_discovery import RepositoryDiscovery

import logging
import colorlog
from pathlib import Path
import sys

from dataset_pipeline.modules.repo_discovery import RepositoryDiscovery


def setup_logging():
    """
    Configure colored console logging + file logging.
    """
    # Console handler with colors
    console_handler = colorlog.StreamHandler()
    console_handler.setFormatter(colorlog.ColoredFormatter(
        '%(log_color)s%(levelname)-8s%(reset)s %(blue)s%(message)s',
        datefmt=None,
        reset=True,
        log_colors={
            'DEBUG': 'cyan',
            'INFO': 'green',
            'WARNING': 'yellow',
            'ERROR': 'red',
            'CRITICAL': 'red,bg_white',
        }
    ))
    
    # File handler (no colors)
    from pathlib import Path
    log_dir = Path("dataset_pipeline/logs")
    log_dir.mkdir(exist_ok=True)
    
    file_handler = logging.FileHandler(log_dir / "pipeline.log")
    file_handler.setFormatter(logging.Formatter(
        '%(asctime)s - %(levelname)-8s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    ))
    
    # Configure root logger
    logger = colorlog.getLogger()
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    logger.setLevel(logging.INFO)
    
    return logger


def main():
    """Main pipeline execution."""
    
    # Setup logging
    logger = setup_logging()
    logger.info("="*60)
    logger.info("Bug-Fix Recommender Dataset Pipeline v1.0")
    logger.info("="*60)
    
    # Get config path
    config_path = Path("dataset_pipeline/config/config.yaml")
    
    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        sys.exit(1)
    
    try:
        # STEP 1: Repository Discovery
        logger.info("\n" + "="*60)
        logger.info("STEP 1: Repository Discovery")
        logger.info("="*60)
        
        discovery = RepositoryDiscovery(config_path)
        
        # Check if we already have repos
        stats = discovery.get_discovery_stats()
        if stats.get('discovered', 0) > 0:
            logger.info(f"Found {stats['discovered']} repos already discovered")
            proceed = input("Skip discovery and proceed to extraction? (y/n): ").lower()
            
            if proceed == 'y':
                logger.info("Skipping discovery phase")
            else:
                discovered = discovery.discover_repositories(
                    max_repos=500,
                    validate=True
                )
                logger.info(f"Discovered {discovered} new repositories")
        else:
            discovered = discovery.discover_repositories(
                max_repos=500,
                validate=True
            )
            logger.info(f"Discovered {discovered} repositories")
        
        discovery.close()
        
        # STEP 2: Bug-Fix Extraction
        logger.info("\n" + "="*60)
        logger.info("STEP 2: Bug-Fix Commit Extraction")
        logger.info("="*60)
        
        from dataset_pipeline.modules.bug_fix_extractor import BugFixExtractor
        
        extractor = BugFixExtractor(config_path)
        
        # Extract from all repos
        total_pairs = extractor.extract_all(max_repos=None)  # None = process all
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Extraction Summary:")
        logger.info(f"  Bug-fix pairs extracted: {total_pairs}")
        logger.info(f"{'='*60}\n")
        
        extractor.close()
        
        logger.info("Pipeline completed successfully!")
        
    except KeyboardInterrupt:
        logger.warning("\nPipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()