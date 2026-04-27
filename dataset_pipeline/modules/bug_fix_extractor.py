"""
Bug-fix commit extractor - clones repos and extracts bug-fix code pairs.
"""

import logging
import yaml
import re
import tempfile
import shutil
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import git
from git import Repo

from dataset_pipeline.utils.database import DatabaseManager

logger = logging.getLogger(__name__)


class BugFixExtractor:
    """
    Extracts bug-fix commits from repositories.
    
    Pipeline:
    1. Clone repo (shallow, last N commits only)
    2. Search commit messages for bug-fix keywords
    3. Parse diffs to extract before/after code
    4. Store pairs in database
    5. Clean up (delete repo to save space)
    """
    
    def __init__(self, config_path):
        """
        Initialize extractor.
        
        Args:
            config_path: Path to config.yaml file
        """
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize database
        db_path = self.config['storage']['database_path']
        self.db = DatabaseManager(db_path)
        
        # Get language config
        self.lang_config = self.config['languages']['java']
        
        # Compile regex for bug keywords (case-insensitive)
        keywords = self.lang_config['bug_keywords']
        self.bug_pattern = re.compile(
            r'\b(' + '|'.join(keywords) + r')\b',
            re.IGNORECASE
        )
        
        # Temp directory for cloning
        self.temp_dir = Path(self.config['storage']['temp_clone_dir'])
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("Bug-fix extractor initialized")
    
    def is_bug_fix_commit(self, commit_message):
        """
        Check if commit message indicates a bug fix.
        
        Args:
            commit_message: Commit message text
            
        Returns:
            True if likely a bug fix
            
        Why this matters:
        - Not all commits are bug fixes
        - Keywords like "fix", "bug", "patch" are strong signals
        - We want to avoid feature additions, refactors, etc.
        """
        if not commit_message:
            return False
        
        # Check for bug keywords
        if self.bug_pattern.search(commit_message):
            # Exclude common false positives
            exclude_patterns = [
                r'typo',           # Typo fixes aren't logic bugs
                r'formatting',     # Code style changes
                r'update.*dependency',  # Dependency updates
                r'merge',          # Merge commits
                r'readme',         # Documentation
                r'comment',        # Comment changes
            ]
            
            for pattern in exclude_patterns:
                if re.search(pattern, commit_message, re.IGNORECASE):
                    return False
            
            return True
        
        return False
    
    def is_valid_java_file(self, file_path):
        """
        Check if file is a valid Java source file.
        
        Args:
            file_path: Path to file
            
        Returns:
            True if valid Java file we should process
        """
        # Must be .java file
        if not file_path.endswith('.java'):
            return False
        
        # Exclude test files
        exclude_paths = self.lang_config['exclude_paths']
        for exclude in exclude_paths:
            if exclude.replace('*/', '').replace('/*', '') in file_path:
                return False
        
        return True
    
    def extract_diff_hunks(self, diff_text):
        """
        Parse git diff and extract code changes.
        
        Args:
            diff_text: Raw git diff text
            
        Returns:
            List of (buggy_code, fixed_code) tuples
            
        How git diffs work:
        - Lines starting with "-" are removed (buggy code)
        - Lines starting with "+" are added (fixed code)
        - Lines starting with " " are context (unchanged)
        
        Example diff:
```
        @@ -10,3 +10,3 @@
         public void test() {
        -    if (x = 5) {  // Bug: assignment instead of comparison
        +    if (x == 5) { // Fix: correct comparison
             doSomething();
```
        """
        hunks = []
        
        # Split diff into hunks (each @@ section)
        hunk_pattern = re.compile(r'@@ -(\d+),?(\d*) \+(\d+),?(\d*) @@')
        current_hunk = {'removed': [], 'added': [], 'context': []}
        
        for line in diff_text.split('\n'):
            if hunk_pattern.match(line):
                # Save previous hunk if it has changes
                if current_hunk['removed'] or current_hunk['added']:
                    buggy = '\n'.join(current_hunk['removed'])
                    fixed = '\n'.join(current_hunk['added'])
                    context = '\n'.join(current_hunk['context'])
                    
                    if buggy and fixed:  # Must have both sides
                        hunks.append((buggy, fixed, context))
                
                # Start new hunk
                current_hunk = {'removed': [], 'added': [], 'context': []}
            
            elif line.startswith('-') and not line.startswith('---'):
                # Removed line (buggy code)
                current_hunk['removed'].append(line[1:])  # Remove '-' prefix
            
            elif line.startswith('+') and not line.startswith('+++'):
                # Added line (fixed code)
                current_hunk['added'].append(line[1:])  # Remove '+' prefix
            
            elif line.startswith(' '):
                # Context line (unchanged)
                current_hunk['context'].append(line[1:])
        
        # Don't forget last hunk
        if current_hunk['removed'] or current_hunk['added']:
            buggy = '\n'.join(current_hunk['removed'])
            fixed = '\n'.join(current_hunk['added'])
            context = '\n'.join(current_hunk['context'])
            
            if buggy and fixed:
                hunks.append((buggy, fixed, context))
        
        return hunks
    
    def clone_repository(self, repo_data):
        """
        Clone repository with shallow depth.
        
        Args:
            repo_data: Repository dictionary from database
            
        Returns:
            Repo object if successful, None otherwise
            
        Why shallow clone:
        - --depth=50 means only last 50 commits
        - Saves 90% of disk space and time
        - Still captures recent bug fixes (most important)
        """
        repo_name = repo_data['full_name'].replace('/', '_')
        clone_path = self.temp_dir / repo_name
        
        # Remove if already exists
        if clone_path.exists():
            shutil.rmtree(clone_path)
        
        try:
            clone_depth = self.config['extraction']['clone_depth']
            
            logger.info(f"Cloning {repo_data['full_name']} (depth={clone_depth})...")
            
            repo = Repo.clone_from(
                repo_data['clone_url'],
                clone_path,
                depth=clone_depth,
                single_branch=True
            )
            
            return repo
            
        except Exception as e:
            logger.error(f"Failed to clone {repo_data['full_name']}: {e}")
            return None
    
    def extract_from_repository(self, repo_data):
        """
        Extract bug-fix pairs from a single repository.
        
        Args:
            repo_data: Repository dictionary from database
            
        Returns:
            Number of pairs extracted
        """
        pairs_count = 0
        
        # Clone repository
        repo = self.clone_repository(repo_data)
        if not repo:
            return 0
        
        try:
            # Get commit list
            commits = list(repo.iter_commits())
            logger.info(f"Processing {len(commits)} commits from {repo_data['full_name']}")
            
            for commit in commits:
                try:
                    # Check if bug fix
                    if not self.is_bug_fix_commit(commit.message):
                        continue
                    
                    # Skip merge commits
                    if len(commit.parents) > 1:
                        continue
                    
                    # Get diff stats
                    stats = commit.stats.total
                    lines_changed = stats['lines'] if 'lines' in stats else stats['insertions'] + stats['deletions']
                    
                    # Filter by size
                    min_size = self.lang_config['min_commit_size']
                    max_size = self.lang_config['max_commit_size']
                    
                    if lines_changed < min_size or lines_changed > max_size:
                        continue
                    
                    # Store commit metadata
                    commit_data = {
                        'repo_id': repo_data['id'],
                        'commit_sha': commit.hexsha,
                        'message': commit.message[:500],  # Truncate long messages
                        'author': str(commit.author.name) if commit.author else 'Unknown',
                        'date': commit.committed_datetime.isoformat(),
                        'files_changed': stats['files'],
                        'insertions': stats['insertions'],
                        'deletions': stats['deletions'],
                        'is_bug_fix': True
                    }
                    
                    commit_id = self.db.insert_commit(commit_data)
                    if not commit_id:
                        continue  # Already processed
                    
                    # Process each changed file
                    if not commit.parents:
                        continue  # Skip initial commit
                    
                    parent = commit.parents[0]
                    diffs = parent.diff(commit, create_patch=True)
                    
                    for diff in diffs:
                        # Check if Java file
                        if not diff.a_path or not self.is_valid_java_file(diff.a_path):
                            continue
                        
                        # Get diff text
                        diff_text = diff.diff.decode('utf-8', errors='ignore') if diff.diff else ''
                        
                        if not diff_text:
                            continue
                        
                        # Extract hunks
                        hunks = self.extract_diff_hunks(diff_text)
                        
                        for buggy, fixed, context in hunks:
                            # Skip if too small
                            if len(buggy.strip()) < 10 or len(fixed.strip()) < 10:
                                continue
                            
                            # Store pair
                            pair_data = {
                                'commit_id': commit_id,
                                'file_path': diff.a_path,
                                'buggy_code': buggy,
                                'fixed_code': fixed,
                                'diff_context': context[:1000],  # Limit context size
                                'bug_type': 'unknown',  # We'll classify later
                                'lines_changed': len(buggy.split('\n')) + len(fixed.split('\n'))
                            }
                            
                            pair_id = self.db.insert_bug_fix_pair(pair_data)
                            
                            if pair_id:
                                pairs_count += 1
                    
                    # Mark commit as extracted
                    self.db.mark_commit_extracted(commit_id)
                    
                except Exception as e:
                    logger.warning(f"Error processing commit {commit.hexsha[:8]}: {e}")
                    continue
            
            logger.info(f"Extracted {pairs_count} pairs from {repo_data['full_name']}")
            
        except Exception as e:
            logger.error(f"Error extracting from {repo_data['full_name']}: {e}")
        
        finally:
            # Clean up: delete cloned repo
            repo_path = Path(repo.working_dir)
            repo.close()
            
            if repo_path.exists():
                try:
                    # Windows-safe deletion (handles read-only files)
                    def force_remove_readonly(func, path, exc_info):
                        """
                        Error handler for Windows read-only files.
                        
                        Why needed:
                        - Git marks some files as read-only on Windows
                        - shutil.rmtree fails on read-only files
                        - This removes read-only attribute and retries
                        """
                        import os
                        import stat
                        
                        # Check if it's a permission error
                        if not os.access(path, os.W_OK):
                            # Remove read-only attribute
                            os.chmod(path, stat.S_IWUSR | stat.S_IREAD)
                            # Retry deletion
                            func(path)
                        else:
                            raise
                    
                    shutil.rmtree(repo_path, onerror=force_remove_readonly)
                    logger.debug(f"Cleaned up {repo_path}")
                    
                except Exception as e:
                    logger.warning(f"Could not delete {repo_path}: {e}")
                    # Don't fail - we'll clean up manually later
        
        return pairs_count
    
    def extract_all(self, max_repos=None):
        """
        Extract bug-fix pairs from all discovered repositories.
        
        Args:
            max_repos: Maximum number of repos to process (None = all)
            
        Returns:
            Total number of pairs extracted
        """
        # Get repositories with status 'discovered'
        repos = self.db.get_repositories_by_status('discovered')
        
        if max_repos:
            repos = repos[:max_repos]
        
        logger.info(f"Starting extraction from {len(repos)} repositories")
        
        total_pairs = 0
        
        # Process each repository
        for repo in tqdm(repos, desc="Extracting bug-fixes", unit="repo"):
            try:
                pairs = self.extract_from_repository(repo)
                total_pairs += pairs
                
                # Update repo status
                if pairs > 0:
                    self.db.update_repository_status(
                        repo['id'],
                        'extracted',
                        f"Extracted {pairs} bug-fix pairs"
                    )
                else:
                    self.db.update_repository_status(
                        repo['id'],
                        'no_bugs_found',
                        "No qualifying bug-fix commits found"
                    )
                
            except Exception as e:
                logger.error(f"Failed to process {repo['full_name']}: {e}")
                self.db.update_repository_status(
                    repo['id'],
                    'error',
                    f"Extraction failed: {str(e)[:200]}"
                )
        
        logger.info(f"Extraction complete: {total_pairs} total pairs extracted")
        return total_pairs
    
    def close(self):
        """Clean up resources."""
        self.db.close()
        logger.info("Bug-fix extractor closed")