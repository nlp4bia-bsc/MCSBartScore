from bart_score import BARTScorer
import os
import random
import pandas as pd
from tqdm import tqdm
from pathlib import Path
import numpy as np

def get_all_file_ids(file_dir):
    """Extract all unique file IDs from the directory."""
    all_files = os.listdir(file_dir)
    file_ids = set()
    
    for filename in all_files:
        if filename.endswith('_sum.txt'):
            file_id = filename.removesuffix('_sum.txt')
            file_ids.add(file_id)
    
    return sorted(list(file_ids))

def load_file_content(file_path):
    """Load and return file content."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()

def compute_bart_scores(mcs_dir, output_csv='bart_scores_evaluation.csv', 
                       n_random_samples=5, seed=42):
    """
    Compute BART scores for all cases with matching and multiple unmatching summaries.
    
    Args:
        mcs_dir: Directory containing the case and summary files
        output_csv: Output CSV filename
        n_random_samples: Number of random unaligned samples per case
        seed: Random seed for reproducibility
    """
    random.seed(seed)
    
    # Initialize BART scorer
    print("Initializing BART scorer...")
    scorer = BARTScorer(device='cuda:0', checkpoint='facebook/bart-large-cnn')
    
    # Get all file IDs
    print("Loading file IDs...")
    file_ids = get_all_file_ids(mcs_dir)
    print(f"Found {len(file_ids)} cases to evaluate")
    
    if len(file_ids) < n_random_samples + 1:
        print(f"Warning: Only {len(file_ids)} cases found. Reducing n_random_samples to {len(file_ids)-1}")
        n_random_samples = max(1, len(file_ids) - 1)
    
    results = []
    
    # Process each case
    print(f"Computing BART scores with {n_random_samples} random samples per case...")
    for file_id in tqdm(file_ids, desc="Processing cases"):
        # Load the case and its matching summary
        case_path = os.path.join(mcs_dir, f"{file_id}.txt")
        summ_path = os.path.join(mcs_dir, f"{file_id}_sum.txt")
        
        if not os.path.exists(case_path) or not os.path.exists(summ_path):
            print(f"Warning: Missing files for {file_id}, skipping...")
            continue
        
        case = load_file_content(case_path)
        summ = load_file_content(summ_path)
        
        # Compute aligned score
        aligned_score = scorer.score([case], [summ], batch_size=1)[0]
        
        # Select n_random_samples different summaries for unaligned comparison
        other_file_ids = [fid for fid in file_ids if fid != file_id]
        random_samples = random.sample(other_file_ids, n_random_samples)
        
        # Load all random summaries
        random_summaries = []
        for rnd_file_id in random_samples:
            rnd_summ_path = os.path.join(mcs_dir, f"{rnd_file_id}_sum.txt")
            random_summaries.append(load_file_content(rnd_summ_path))
        
        # Compute unaligned scores in batch
        cases_batch = [case] * n_random_samples
        unaligned_scores = scorer.score(cases_batch, random_summaries, batch_size=n_random_samples)
        
        # Calculate mean unaligned score
        mean_unaligned_score = np.mean(unaligned_scores)
        
        # Prepare result dictionary
        result = {
            'case_id': file_id,
            'aligned_score': aligned_score,
            'mean_unaligned_score': mean_unaligned_score,
            'score_difference_mean': aligned_score - mean_unaligned_score,
        }
        
        # Add individual unaligned scores and their case IDs
        for i, (rnd_id, score) in enumerate(zip(random_samples, unaligned_scores), 1):
            result[f'unaligned_case_id_{i}'] = rnd_id
            result[f'unaligned_score_{i}'] = score
            result[f'score_difference_{i}'] = aligned_score - score
        
        results.append(result)
    
    # Create DataFrame and save to CSV
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)
    
    # Print summary statistics
    print(f"\n{'='*60}")
    print(f"Results saved to: {output_csv}")
    print(f"{'='*60}")
    print(f"\nSummary Statistics:")
    print(f"Total cases evaluated: {len(df)}")
    print(f"Random samples per case: {n_random_samples}")
    
    print(f"\nAligned Scores:")
    print(f"  Mean: {df['aligned_score'].mean():.4f}")
    print(f"  Std:  {df['aligned_score'].std():.4f}")
    print(f"  Min:  {df['aligned_score'].min():.4f}")
    print(f"  Max:  {df['aligned_score'].max():.4f}")
    
    print(f"\nMean Unaligned Scores (averaged across {n_random_samples} samples):")
    print(f"  Mean: {df['mean_unaligned_score'].mean():.4f}")
    print(f"  Std:  {df['mean_unaligned_score'].std():.4f}")
    print(f"  Min:  {df['mean_unaligned_score'].min():.4f}")
    print(f"  Max:  {df['mean_unaligned_score'].max():.4f}")
    
    # Statistics for individual unaligned scores
    all_unaligned_scores = []
    for i in range(1, n_random_samples + 1):
        all_unaligned_scores.extend(df[f'unaligned_score_{i}'].tolist())
    
    print(f"\nAll Individual Unaligned Scores:")
    print(f"  Mean: {np.mean(all_unaligned_scores):.4f}")
    print(f"  Std:  {np.std(all_unaligned_scores):.4f}")
    print(f"  Min:  {np.min(all_unaligned_scores):.4f}")
    print(f"  Max:  {np.max(all_unaligned_scores):.4f}")
    
    print(f"\nScore Difference (Aligned - Mean Unaligned):")
    print(f"  Mean: {df['score_difference_mean'].mean():.4f}")
    print(f"  Std:  {df['score_difference_mean'].std():.4f}")
    print(f"  Positive differences: {(df['score_difference_mean'] > 0).sum()} ({(df['score_difference_mean'] > 0).sum()/len(df)*100:.1f}%)")
    
    # Variance analysis across random samples
    score_cols = [f'unaligned_score_{i}' for i in range(1, n_random_samples + 1)]
    df['unaligned_score_std'] = df[score_cols].std(axis=1)
    
    print(f"\nVariance Across Random Samples:")
    print(f"  Mean Std Dev: {df['unaligned_score_std'].mean():.4f}")
    print(f"  Max Std Dev:  {df['unaligned_score_std'].max():.4f}")
    print(f"  Min Std Dev:  {df['unaligned_score_std'].min():.4f}")
    
    return df

if __name__ == "__main__":
    mcs_dir = 'gold_std/MultiClinSum_en'
    df = compute_bart_scores(
        mcs_dir, 
        output_csv='bart_scores_evaluation.csv', 
        n_random_samples=5,
        seed=42
    )