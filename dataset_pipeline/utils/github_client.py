"""
GitHub API client wrapper with rate limiting and error handling.
"""

import os
import time
from datetime import datetime
from github import Github, Auth, GithubException, RateLimitExceededException
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential
import logging

logger = logging.getLogger(__name__)

class GitHubClient:
    """
    Wrapper around PyGithub with automatic rate limit handling.
    
    Why this exists:
    - PyGithub doesn't auto-wait for rate limits
    - We need centralized error handling
    - Makes testing easier (mock this class)
    """
    
    def __init__(self, token=None):
        """
        Initialize GitHub client.
        
        Args:
            token: GitHub personal access token (if None, reads from .env)
        """
        # Load token from environment if not provided
        if token is None:
            load_dotenv()
            token = os.getenv('GITHUB_TOKEN')
        
        if not token:
            raise ValueError("GitHub token required. Set GITHUB_TOKEN in .env file")
        
        # Initialize with new auth syntax
        auth = Auth.Token(token)
        self.client = Github(auth=auth)
        
        logger.info("GitHub client initialized")
        self._log_rate_limits()
    
    def _log_rate_limits(self):
        """Log current rate limit status."""
        rate_limit = self.client.get_rate_limit()
        logger.info(f"Rate limits - Core: {rate_limit.core.remaining}/{rate_limit.core.limit}, "
                   f"Search: {rate_limit.search.remaining}/{rate_limit.search.limit}")
    
    def wait_for_rate_limit(self, resource='core'):
        """
        Wait if rate limit is low.
        
        Args:
            resource: 'core' or 'search' API resource
            
        Why this matters:
        - GitHub blocks you if you exceed limits
        - Better to wait than crash the pipeline
        """
        rate_limit = self.client.get_rate_limit()
        
        if resource == 'core':
            remaining = rate_limit.core.remaining
            reset_time = rate_limit.core.reset
        else:
            remaining = rate_limit.search.remaining
            reset_time = rate_limit.search.reset
        
        # If fewer than 50 requests left, wait for reset
        if remaining < 50:
            # Convert datetime to timestamp for calculation
            reset_timestamp = reset_time.timestamp()
            current_timestamp = time.time()
            wait_seconds = (reset_timestamp - current_timestamp) + 10  # +10 sec buffer
            
            logger.warning(f"Rate limit low ({remaining} remaining). Waiting {wait_seconds:.0f} seconds...")
            time.sleep(max(0, wait_seconds))
            self._log_rate_limits()
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    def search_repositories(self, query, max_results=1000):
        """
        Search for repositories with retry logic.
        
        Args:
            query: GitHub search query (e.g., "language:Java stars:>50")
            max_results: Maximum number of results to return
            
        Returns:
            List of repository objects
            
        Why retry decorator:
        - Network can fail temporarily
        - GitHub can return 502/503 errors
        - Exponential backoff: wait 4s, then 8s, then 10s
        """
        self.wait_for_rate_limit('search')
        
        try:
            results = self.client.search_repositories(query=query)
            logger.info(f"Search found {results.totalCount} repositories")
            
            # GitHub API returns paginated results
            # We limit to max_results to avoid excessive API calls
            repos = []
            for i, repo in enumerate(results):
                if i >= max_results:
                    break
                repos.append(repo)
            
            return repos
            
        except RateLimitExceededException:
            logger.warning("Rate limit exceeded during search")
            self.wait_for_rate_limit('search')
            raise  # Retry will catch this
        
        except GithubException as e:
            logger.error(f"GitHub API error: {e.status} - {e.data.get('message', 'Unknown')}")
            raise
    
    def get_repository(self, full_name):
        """
        Get a single repository by full name.
        
        Args:
            full_name: Repository name (e.g., "apache/commons-lang")
            
        Returns:
            Repository object or None if not found
        """
        self.wait_for_rate_limit('core')
        
        try:
            return self.client.get_repo(full_name)
        except GithubException as e:
            if e.status == 404:
                logger.warning(f"Repository not found: {full_name}")
                return None
            raise
    
    def close(self):
        """Close the GitHub connection."""
        self.client.close()
        logger.info("GitHub client closed")