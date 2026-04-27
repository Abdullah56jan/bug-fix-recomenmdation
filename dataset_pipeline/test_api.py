"""
Test GitHub API connection and rate limits.
Run this FIRST to verify setup before building pipeline.
"""

import os
from github import Github, Auth, GithubException
from dotenv import load_dotenv
import sys

def test_github_connection():
    """Test if GitHub API token works and check rate limits."""
    
    # Load environment variables from .env file
    load_dotenv()
    
    # Get token from environment
    token = os.getenv('GITHUB_TOKEN')
    
    if not token:
        print("❌ ERROR: GITHUB_TOKEN not found in .env file")
        print("   Create a .env file with: GITHUB_TOKEN=your_token_here")
        sys.exit(1)
    
    print("🔍 Testing GitHub API connection...")
    print(f"   Token starts with: {token[:10]}...")
    
    try:
        # Initialize GitHub client with new authentication syntax
        auth = Auth.Token(token)
        g = Github(auth=auth)
        
        # Test 1: Get authenticated user
        user = g.get_user()
        print(f"✅ Authenticated as: {user.login}")
        print(f"   Account type: {user.type}")
        print(f"   Public repos: {user.public_repos}")
        
        # Test 2: Check rate limits (updated for PyGithub 2.x)
        rate_limit = g.get_rate_limit()
        
        print(f"\n📊 Rate Limits:")
        print(f"   Core API: {rate_limit.core.remaining}/{rate_limit.core.limit} requests remaining")
        print(f"   Search API: {rate_limit.search.remaining}/{rate_limit.search.limit} requests remaining")
        print(f"   Resets at: {rate_limit.core.reset.strftime('%Y-%m-%d %H:%M:%S')}")
        
        if rate_limit.core.remaining < 100:
            print("⚠️  WARNING: Low rate limit. Wait for reset or use different token.")
        
        # Test 3: Search for a Java repo (to verify search API works)
        print(f"\n🔎 Testing search for Java repositories...")
        query = "language:Java stars:>1000"
        repos = g.search_repositories(query=query)
        
        print(f"   Found {repos.totalCount} repositories matching '{query}'")
        
        # Get first repo safely
        first_repo = None
        for repo in repos:
            first_repo = repo
            break
        
        if first_repo:
            print(f"   Sample repo: {first_repo.full_name}")
            print(f"   Stars: {first_repo.stargazers_count}")
            print(f"   Language: {first_repo.language}")
        
        print("\n✅ All tests passed! API is ready to use.")
        
        # Show remaining limits after tests
        rate_limit_after = g.get_rate_limit()
        print(f"\n📉 Requests used in this test: {rate_limit.core.remaining - rate_limit_after.core.remaining}")
        
        return True
        
    except GithubException as e:
        print(f"❌ GitHub API Error: {e.status} - {e.data.get('message', 'Unknown error')}")
        if e.status == 401:
            print("   Your token is invalid or expired. Generate a new one.")
        elif e.status == 403:
            print("   Rate limit exceeded or token lacks required permissions.")
        return False
        
    except Exception as e:
        print(f"❌ Unexpected error: {type(e).__name__}: {str(e)}")
        import traceback
        print("\n🔍 Debug traceback:")
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_github_connection()
    sys.exit(0 if success else 1)