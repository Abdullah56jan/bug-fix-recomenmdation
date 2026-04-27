"""
Repository discovery module - finds and validates Java repositories on GitHub.
"""

import logging
import yaml
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

from dataset_pipeline.utils.github_client import GitHubClient
from dataset_pipeline.utils.database import DatabaseManager

logger = logging.getLogger(__name__)


class RepositoryDiscovery:
    """
    Discovers and validates GitHub repositories for dataset collection.
    
    Pipeline:
    1. Search GitHub with quality filters
    2. Validate each repository
    3. Store metadata in database
    4. Track progress for resume capability
    """
    
    def __init__(self, config_path):
        """
        Initialize discovery module.
        
        Args:
            config_path: Path to config.yaml file
        """
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize GitHub client
        self.github = GitHubClient()
        
        # Initialize database
        db_path = self.config['storage']['database_path']
        self.db = DatabaseManager(db_path)
        
        logger.info("Repository discovery initialized")
    
    def build_search_query(self):
        """
        Build GitHub search query from config.
        
        Returns:
            Search query string
            
        Example output:
            "language:Java stars:>50 pushed:>2023-01-01 size:<50000"
        
        Why we build it dynamically:
        - Easy to change filters in config.yaml
        - Same code works for Python/JS in v2 (just change config)
        """
        filters = self.config['repo_filters']
        
        query_parts = [
            f"language:{filters['language']}",
            f"stars:>{filters['min_stars']}",
            f"size:<{filters['max_size_kb']}",
            f"pushed:>{filters['pushed_after']}"
        ]
        
        # Optional filters
        if filters.get('exclude_forks', True):
            query_parts.append("fork:false")
        
        if filters.get('exclude_archived', True):
            query_parts.append("archived:false")
        
        query = " ".join(query_parts)
        logger.info(f"Search query: {query}")
        return query
    
    def validate_repository(self, repo):
        """
        Validate if repository meets our quality criteria.
        
        Args:
            repo: PyGithub repository object
            
        Returns:
            (is_valid: bool, reason: str)
            
        Why validation is separate from search:
        - Search returns 1000s of repos
        - We need detailed checks that would slow down search
        - Some repos look good but fail on closer inspection
        """
        filters = self.config['repo_filters']
        
        # Check: Minimum commits (shows maturity)
        try:            
            # Heuristic: Repos older than 1 year with 50+ stars usually have 100+ commits
            from datetime import datetime, timedelta
            
            if repo.created_at:
                age_days = (datetime.now(repo.created_at.tzinfo) - repo.created_at).days
                
                # Skip commit count API call if repo is old enough and popular enough
                if age_days < 365 or repo.stargazers_count < 100:
                    # Do the actual API check for newer/less popular repos
                    commits = repo.get_commits()
                    commit_count = commits.totalCount
                    
                    if commit_count < filters['min_commits']:
                        return False, f"Too few commits ({commit_count} < {filters['min_commits']})"

        except Exception as e:
            logger.warning(f"Could not validate {repo.full_name}: {e}")
            # Don't reject - we'll validate during extraction instead
            pass
        
        # Check: Has issues enabled
        if filters.get('has_issues', True) and not repo.has_issues:
            return False, "Issues not enabled"
        
        # Check: Not empty/too small
        if repo.size == 0:
            return False, "Empty repository"
        
        # Check: Has a license (legal safety)
        if repo.license is None:
            return False, "No license"
        
        # All checks passed
        return True, "Valid"
    
    def extract_repository_metadata(self, repo):
        """
        Extract metadata from repository object.
        
        Args:
            repo: PyGithub repository object
            
        Returns:
            Dictionary with repository data
            
        Why we extract to dict:
        - PyGithub objects can't be serialized
        - Database needs plain Python types
        - Easier to test and debug
        """
        return {
            'full_name': repo.full_name,
            'clone_url': repo.clone_url,
            'stars': repo.stargazers_count,
            'forks': repo.forks_count,
            'size_kb': repo.size,
            'language': repo.language,
            'created_at': repo.created_at.isoformat() if repo.created_at else None,
            'pushed_at': repo.pushed_at.isoformat() if repo.pushed_at else None,
            'has_issues': repo.has_issues,
            'open_issues_count': repo.open_issues_count,
            'license': repo.license.name if repo.license else None,
            'is_fork': repo.fork,
            'is_archived': repo.archived,
            'status': 'discovered'
        }
    
    def discover_repositories(self, max_repos=100, validate=True):
        """Main discovery function - searches and stores repositories."""
        logger.info(f"Starting repository discovery (max: {max_repos}, validate: {validate})")
        
        # Check how many we already have
        current_stats = self.db.get_statistics()
        already_discovered = current_stats.get('discovered', 0)
        
        if already_discovered > 0:
            logger.info(f"Found {already_discovered} repos already in database")
            user_input = input(f"Continue adding repos? (y/n): ").lower()
            if user_input != 'y':
                logger.info("Discovery cancelled by user")
                return already_discovered
        
        # Build search query
        query = self.build_search_query()
        
        # Search GitHub
        try:
            repos = self.github.search_repositories(query, max_results=max_repos)
            logger.info(f"Found {len(repos)} repositories to process")
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return 0
        
        # Process each repository with progress bar
        discovered_count = 0
        validated_count = 0
        
        # tqdm shows progress bar in terminal
        for repo in tqdm(repos, desc="Discovering repos", unit="repo"):
            try:
                # Validate if requested
                if validate:
                    is_valid, reason = self.validate_repository(repo)
                    
                    if not is_valid:
                        logger.debug(f"Skipped {repo.full_name}: {reason}")
                        continue
                    
                    validated_count += 1
                
                # Extract metadata
                repo_data = self.extract_repository_metadata(repo)
                
                # Store in database
                repo_id = self.db.insert_repository(repo_data)
                
                if repo_id:
                    discovered_count += 1
                    logger.info(f"Discovered: {repo.full_name} (ID: {repo_id})")
                
            except Exception as e:
                logger.error(f"Error processing {repo.full_name}: {e}")
                continue
        
        # Log summary
        logger.info(f"Discovery complete: {discovered_count} repos stored")
        if validate:
            logger.info(f"Validation stats: {validated_count} valid out of {len(repos)} searched")
        
        return discovered_count
    
    def get_discovery_stats(self):
        """
        Get statistics about discovered repositories.
        
        Returns:
            Dictionary with stats
        """
        stats = self.db.get_statistics()
        logger.info(f"Database statistics: {stats}")
        return stats
    
    def close(self):
        """Clean up resources."""
        self.github.close()
        self.db.close()
        logger.info("Discovery module closed")