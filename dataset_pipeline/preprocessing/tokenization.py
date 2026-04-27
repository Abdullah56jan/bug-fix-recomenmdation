"""
Code tokenization for CNN training.
Converts Java code to integer sequences.
"""

import re
import json
from pathlib import Path
from collections import Counter
import logging
import pandas as pd
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CodeTokenizer:
    """
    Tokenize Java code for neural network input.
    
    Strategy:
    1. Java-aware tokenization (preserve keywords, operators)
    2. Build vocabulary from training data
    3. Convert code to integer sequences
    4. Pad/truncate to fixed length
    """
    
    def __init__(self, vocab_size=10000, max_seq_length=512):
        """
        Initialize tokenizer.
        
        Args:
            vocab_size: Maximum vocabulary size
            max_seq_length: Maximum sequence length (for padding)
            
        Why 512?
        - Your avg code is ~200 chars = ~50 tokens
        - 512 allows room for longer samples
        - Matches BERT-style models (easy comparison later)
        """
        self.vocab_size = vocab_size
        self.max_seq_length = max_seq_length
        
        # Special tokens
        self.PAD_TOKEN = '<PAD>'
        self.UNK_TOKEN = '<UNK>'
        self.START_TOKEN = '<START>'
        self.END_TOKEN = '<END>'
        
        # Will be built from data
        self.token_to_id = {}
        self.id_to_token = {}
        
        logger.info(f"Tokenizer initialized (vocab_size={vocab_size}, max_len={max_seq_length})")
    
    def tokenize_code(self, code):
        """
        Tokenize Java code.
        
        Strategy:
        - Preserve Java keywords (if, else, return, etc.)
        - Preserve operators (==, !=, &&, etc.)
        - Split identifiers by camelCase and snake_case
        - Preserve string literals as single tokens
        - Preserve numbers as single tokens
        
        Example:
        Input:  "if (x == null) return false;"
        Output: ['if', '(', 'x', '==', 'null', ')', 'return', 'false', ';']
        """
        if not code or not isinstance(code, str):
            return []
        
        # Step 1: Preserve string literals
        # Replace "string" and 'string' with placeholder
        strings = []
        def save_string(match):
            strings.append(match.group(0))
            return f'__STR{len(strings)-1}__'
        
        code = re.sub(r'"[^"]*"', save_string, code)
        code = re.sub(r"'[^']*'", save_string, code)
        
        # Step 2: Tokenize by whitespace and special characters
        # Keep operators together (==, !=, <=, >=, &&, ||, etc.)
        pattern = r'(\w+|==|!=|<=|>=|&&|\|\||[^\w\s])'
        tokens = re.findall(pattern, code)
        
        # Step 3: Split camelCase and snake_case identifiers
        final_tokens = []
        for token in tokens:
            # Restore string literals
            if token.startswith('__STR') and token.endswith('__'):
                try:
                    idx = int(token[5:-2])  # Extract number from __STR{num}__
                    if idx < len(strings):
                        final_tokens.append('<STRING>')  # Use generic string token
                    else:
                        final_tokens.append(token.lower())
                except (ValueError, IndexError):
                    final_tokens.append(token.lower())
            # Split camelCase
            elif re.match(r'^[a-z][a-zA-Z0-9]*$', token):
                # Split on capital letters
                subtokens = re.findall(r'[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)', token)
                if subtokens:
                    final_tokens.extend([t.lower() for t in subtokens])
                else:
                    final_tokens.append(token.lower())
            # Split snake_case
            elif '_' in token and not token.startswith('__'):
                final_tokens.extend([t for t in token.split('_') if t])
            # Numbers
            elif token.isdigit():
                final_tokens.append('<NUM>')
            else:
                final_tokens.append(token.lower())
        
        return final_tokens
    
    def build_vocabulary(self, code_samples, min_freq=2):
        """
        Build vocabulary from code samples.
        
        Args:
            code_samples: List of code strings
            min_freq: Minimum frequency for token to be included
            
        Why min_freq=2?
        - Tokens appearing once are likely typos or rare identifiers
        - Reduces vocabulary size without losing much information
        """
        logger.info("Building vocabulary...")
        
        # Count token frequencies
        token_counts = Counter()
        
        for code in tqdm(code_samples, desc="Tokenizing"):
            tokens = self.tokenize_code(code)
            token_counts.update(tokens)
        
        logger.info(f"Found {len(token_counts)} unique tokens")
        
        # Filter by frequency and take top vocab_size
        filtered_tokens = [
            token for token, count in token_counts.items()
            if count >= min_freq
        ]
        
        # Sort by frequency (most common first)
        sorted_tokens = sorted(
            filtered_tokens,
            key=lambda t: token_counts[t],
            reverse=True
        )[:self.vocab_size - 4]  # Reserve 4 for special tokens
        
        # Build vocabulary
        self.token_to_id = {
            self.PAD_TOKEN: 0,
            self.UNK_TOKEN: 1,
            self.START_TOKEN: 2,
            self.END_TOKEN: 3
        }
        
        for idx, token in enumerate(sorted_tokens, start=4):
            self.token_to_id[token] = idx
        
        # Reverse mapping
        self.id_to_token = {v: k for k, v in self.token_to_id.items()}
        
        logger.info(f"Vocabulary size: {len(self.token_to_id)}")
        logger.info(f"Most common tokens: {sorted_tokens[:10]}")
        
        return self.token_to_id
    
    def encode(self, code, add_special_tokens=True):
        """
        Convert code to integer sequence.
        
        Args:
            code: Code string
            add_special_tokens: Whether to add START/END tokens
            
        Returns:
            List of token IDs
        """
        tokens = self.tokenize_code(code)
        
        # Convert to IDs
        ids = [
            self.token_to_id.get(token, self.token_to_id[self.UNK_TOKEN])
            for token in tokens
        ]
        
        # Add special tokens
        if add_special_tokens:
            ids = [self.token_to_id[self.START_TOKEN]] + ids + [self.token_to_id[self.END_TOKEN]]
        
        return ids
    
    def decode(self, ids):
        """
        Convert integer sequence back to code.
        
        Args:
            ids: List of token IDs
            
        Returns:
            Code string
        """
        tokens = [
            self.id_to_token.get(id, self.UNK_TOKEN)
            for id in ids
        ]
        
        # Remove special tokens
        tokens = [t for t in tokens if t not in [self.PAD_TOKEN, self.START_TOKEN, self.END_TOKEN]]
        
        return ' '.join(tokens)
    
    def pad_sequence(self, ids, max_length=None):
        """
        Pad or truncate sequence to fixed length.
        
        Args:
            ids: List of token IDs
            max_length: Target length (default: self.max_seq_length)
            
        Returns:
            Padded/truncated list
        """
        if max_length is None:
            max_length = self.max_seq_length
        
        if len(ids) > max_length:
            # Truncate (keep first max_length tokens)
            return ids[:max_length]
        else:
            # Pad with PAD_TOKEN
            return ids + [self.token_to_id[self.PAD_TOKEN]] * (max_length - len(ids))
    
    def save(self, output_path):
        """Save vocabulary to file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        vocab_data = {
            'vocab_size': self.vocab_size,
            'max_seq_length': self.max_seq_length,
            'token_to_id': self.token_to_id,
            'id_to_token': self.id_to_token
        }
        
        with open(output_path, 'w') as f:
            json.dump(vocab_data, f, indent=2)
        
        logger.info(f"Vocabulary saved to {output_path}")
    
    def load(self, input_path):
        """Load vocabulary from file."""
        with open(input_path, 'r') as f:
            vocab_data = json.load(f)
        
        self.vocab_size = vocab_data['vocab_size']
        self.max_seq_length = vocab_data['max_seq_length']
        self.token_to_id = vocab_data['token_to_id']
        # Convert string keys back to integers for id_to_token
        self.id_to_token = {int(k): v for k, v in vocab_data['id_to_token'].items()}
        
        logger.info(f"Vocabulary loaded from {input_path}")


def prepare_tokenized_dataset(
    data_path="dataset_pipeline/data/pairs/bug_fix_pairs_clean.parquet",
    output_dir="dataset_pipeline/data/preprocessed",
    vocab_size=10000,
    max_seq_length=512
):
    """
    Tokenize entire dataset and save for training.
    
    Creates:
    - tokenizer.json (vocabulary)
    - train_data.json (tokenized training pairs)
    - stats.txt (statistics about tokenization)
    """
    logger.info("="*60)
    logger.info("DATASET TOKENIZATION")
    logger.info("="*60)
    
    # Load data
    logger.info(f"Loading dataset from {data_path}...")
    df = pd.read_parquet(data_path)
    logger.info(f"Loaded {len(df)} pairs")
    
    # Initialize tokenizer
    tokenizer = CodeTokenizer(vocab_size=vocab_size, max_seq_length=max_seq_length)
    
    # Build vocabulary from ALL code (buggy + fixed)
    all_code = list(df['buggy_code']) + list(df['fixed_code'])
    tokenizer.build_vocabulary(all_code, min_freq=2)
    
    # Tokenize all pairs
    logger.info("Tokenizing dataset...")
    tokenized_pairs = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
        buggy_ids = tokenizer.encode(row['buggy_code'])
        fixed_ids = tokenizer.encode(row['fixed_code'])
        
        # Pad sequences
        buggy_padded = tokenizer.pad_sequence(buggy_ids)
        fixed_padded = tokenizer.pad_sequence(fixed_ids)
        
        tokenized_pairs.append({
            'pair_id': row['pair_id'],
            'repository': row['repository'],
            'buggy_tokens': buggy_padded,
            'fixed_tokens': fixed_padded,
            'buggy_length': len(buggy_ids),
            'fixed_length': len(fixed_ids),
            'lines_changed': row['lines_changed']
        })
    
    # Save tokenizer
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    tokenizer.save(output_path / "tokenizer.json")
    
    # Save tokenized data
    tokenized_df = pd.DataFrame(tokenized_pairs)
    tokenized_df.to_parquet(output_path / "tokenized_pairs.parquet", index=False)
    
    # Generate statistics
    stats = {
        'Total pairs': len(tokenized_pairs),
        'Vocabulary size': len(tokenizer.token_to_id),
        'Max sequence length': max_seq_length,
        'Avg buggy length': tokenized_df['buggy_length'].mean(),
        'Avg fixed length': tokenized_df['fixed_length'].mean(),
        'Max buggy length': tokenized_df['buggy_length'].max(),
        'Max fixed length': tokenized_df['fixed_length'].max(),
        'Pairs exceeding max_length': (
            (tokenized_df['buggy_length'] > max_seq_length) | 
            (tokenized_df['fixed_length'] > max_seq_length)
        ).sum()
    }
    
    stats_path = output_path / "tokenization_stats.txt"
    with open(stats_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("TOKENIZATION STATISTICS\n")
        f.write("="*60 + "\n\n")
        for key, value in stats.items():
            f.write(f"{key}: {value}\n")
    
    logger.info("\n" + "="*60)
    logger.info("TOKENIZATION COMPLETE")
    logger.info("="*60)
    logger.info(f"Vocabulary size: {len(tokenizer.token_to_id)}")
    logger.info(f"Avg buggy length: {stats['Avg buggy length']:.1f} tokens")
    logger.info(f"Avg fixed length: {stats['Avg fixed length']:.1f} tokens")
    logger.info(f"Pairs exceeding max_length: {stats['Pairs exceeding max_length']}")
    logger.info(f"\nFiles saved to: {output_path}")
    logger.info("  - tokenizer.json")
    logger.info("  - tokenized_pairs.parquet")
    logger.info("  - tokenization_stats.txt")
    
    return tokenizer, tokenized_df, stats


if __name__ == "__main__":
    tokenizer, data, stats = prepare_tokenized_dataset()
    
    # Test tokenization
    print("\n" + "="*60)
    print("TOKENIZATION TEST")
    print("="*60)
    
    sample_code = "if (x == null) return false;"
    tokens = tokenizer.tokenize_code(sample_code)
    ids = tokenizer.encode(sample_code)
    decoded = tokenizer.decode(ids)
    
    print(f"Original: {sample_code}")
    print(f"Tokens: {tokens}")
    print(f"IDs: {ids[:20]}...")  # Show first 20 IDs
    print(f"Decoded: {decoded}")
    
    print("\n✅ Tokenization successful!")