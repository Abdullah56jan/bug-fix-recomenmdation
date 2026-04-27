"""
SQLite database manager for storing repository and commit metadata.
"""

import sqlite3
import logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

class DatabaseManager:
    """
    Manages SQLite database for pipeline metadata.
    
    Why SQLite:
    - No server setup needed
    - Fast enough for our scale
    - ACID transactions (safe for crashes)
    - Single file = easy backup
    """
    
    def __init__(self, db_path):
        """
        Initialize database connection.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row  # Access columns by name
        
        self._create_tables()
        logger.info(f"Database initialized at {self.db_path}")
    
    def _create_tables(self):
        """Create database schema if it doesn't exist."""
        
        cursor = self.conn.cursor()
        
        # Repositories table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS repositories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT UNIQUE NOT NULL,
                clone_url TEXT NOT NULL,
                stars INTEGER,
                forks INTEGER,
                size_kb INTEGER,
                language TEXT,
                created_at TEXT,
                pushed_at TEXT,
                has_issues BOOLEAN,
                open_issues_count INTEGER,
                license TEXT,
                is_fork BOOLEAN,
                is_archived BOOLEAN,
                status TEXT DEFAULT 'discovered',
                discovered_at TEXT,
                notes TEXT
            )
        """)
        
        # Commits table (NEW)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS commits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                repo_id INTEGER NOT NULL,
                commit_sha TEXT NOT NULL,
                message TEXT,
                author TEXT,
                date TEXT,
                files_changed INTEGER,
                insertions INTEGER,
                deletions INTEGER,
                is_bug_fix BOOLEAN DEFAULT 0,
                extracted BOOLEAN DEFAULT 0,
                FOREIGN KEY (repo_id) REFERENCES repositories(id),
                UNIQUE(repo_id, commit_sha)
            )
        """)
        
        # Bug-fix pairs table (NEW)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS bug_fix_pairs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                commit_id INTEGER NOT NULL,
                file_path TEXT NOT NULL,
                buggy_code TEXT NOT NULL,
                fixed_code TEXT NOT NULL,
                diff_context TEXT,
                bug_type TEXT,
                lines_changed INTEGER,
                created_at TEXT,
                FOREIGN KEY (commit_id) REFERENCES commits(id)
            )
        """)
        
        # Create indexes for faster lookups
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_status ON repositories(status)
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_language ON repositories(language)
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_repo_commits ON commits(repo_id)
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_is_bug_fix ON commits(is_bug_fix)
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_commit_pairs ON bug_fix_pairs(commit_id)
        """)
        
        self.conn.commit()
        logger.info("Database tables created/verified")
    
    def insert_repository(self, repo_data):
        """
        Insert a repository into the database.
        
        Args:
            repo_data: Dictionary with repository information
            
        Returns:
            Repository ID if successful, None otherwise
        """
        cursor = self.conn.cursor()
        
        try:
            cursor.execute("""
                INSERT INTO repositories (
                    full_name, clone_url, stars, forks, size_kb, language,
                    created_at, pushed_at, has_issues, open_issues_count,
                    license, is_fork, is_archived, status, discovered_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                repo_data['full_name'],
                repo_data['clone_url'],
                repo_data['stars'],
                repo_data['forks'],
                repo_data['size_kb'],
                repo_data['language'],
                repo_data['created_at'],
                repo_data['pushed_at'],
                repo_data['has_issues'],
                repo_data['open_issues_count'],
                repo_data['license'],
                repo_data['is_fork'],
                repo_data['is_archived'],
                repo_data.get('status', 'discovered'),
                datetime.now().isoformat()
            ))
            
            self.conn.commit()
            return cursor.lastrowid
            
        except sqlite3.IntegrityError:
            logger.warning(f"Repository {repo_data['full_name']} already exists")
            return None
        except Exception as e:
            logger.error(f"Error inserting repository: {e}")
            self.conn.rollback()
            return None
    
    def get_repositories_by_status(self, status):
        """
        Get all repositories with a specific status.
        
        Args:
            status: Status to filter by ('discovered', 'validated', etc.)
            
        Returns:
            List of repository dictionaries
        """
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM repositories WHERE status = ?", (status,))
        return [dict(row) for row in cursor.fetchall()]
    
    def update_repository_status(self, repo_id, status, notes=None):
        """
        Update repository status.
        
        Args:
            repo_id: Repository ID
            status: New status
            notes: Optional notes about the status change
        """
        cursor = self.conn.cursor()
        
        if notes:
            cursor.execute("""
                UPDATE repositories 
                SET status = ?, notes = ?
                WHERE id = ?
            """, (status, notes, repo_id))
        else:
            cursor.execute("""
                UPDATE repositories 
                SET status = ?
                WHERE id = ?
            """, (status, repo_id))
        
        self.conn.commit()
    
    def get_statistics(self):
        """
        Get database statistics.
        
        Returns:
            Dictionary with counts by status
        """
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT status, COUNT(*) as count 
            FROM repositories 
            GROUP BY status
        """)
        
        stats = {row['status']: row['count'] for row in cursor.fetchall()}
        return stats
    def insert_commit(self, commit_data):
        """
        Insert a commit into the database.
        
        Args:
            commit_data: Dictionary with commit information
            
        Returns:
            Commit ID if successful, None otherwise
        """
        cursor = self.conn.cursor()
        
        try:
            cursor.execute("""
                INSERT INTO commits (
                    repo_id, commit_sha, message, author, date,
                    files_changed, insertions, deletions, is_bug_fix
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                commit_data['repo_id'],
                commit_data['commit_sha'],
                commit_data['message'],
                commit_data['author'],
                commit_data['date'],
                commit_data['files_changed'],
                commit_data['insertions'],
                commit_data['deletions'],
                commit_data['is_bug_fix']
            ))
            
            self.conn.commit()
            return cursor.lastrowid
            
        except sqlite3.IntegrityError:
            logger.debug(f"Commit {commit_data['commit_sha'][:8]} already exists")
            return None
        except Exception as e:
            logger.error(f"Error inserting commit: {e}")
            self.conn.rollback()
            return None

    def insert_bug_fix_pair(self, pair_data):
        """
        Insert a bug-fix pair into the database.
        
        Args:
            pair_data: Dictionary with pair information
            
        Returns:
            Pair ID if successful, None otherwise
        """
        cursor = self.conn.cursor()
        
        try:
            cursor.execute("""
                INSERT INTO bug_fix_pairs (
                    commit_id, file_path, buggy_code, fixed_code,
                    diff_context, bug_type, lines_changed, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                pair_data['commit_id'],
                pair_data['file_path'],
                pair_data['buggy_code'],
                pair_data['fixed_code'],
                pair_data.get('diff_context', ''),
                pair_data.get('bug_type', 'unknown'),
                pair_data['lines_changed'],
                datetime.now().isoformat()
            ))
            
            self.conn.commit()
            return cursor.lastrowid
            
        except Exception as e:
            logger.error(f"Error inserting bug-fix pair: {e}")
            self.conn.rollback()
            return None

    def mark_commit_extracted(self, commit_id):
        """Mark a commit as extracted."""
        cursor = self.conn.cursor()
        cursor.execute("UPDATE commits SET extracted = 1 WHERE id = ?", (commit_id,))
        self.conn.commit()

    def get_bug_fix_pairs_count(self):
        """Get total number of bug-fix pairs."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM bug_fix_pairs")
        return cursor.fetchone()[0]
    
    def close(self):
        """Close database connection."""
        self.conn.close()
        logger.info("Database connection closed")