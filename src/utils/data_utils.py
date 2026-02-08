# src/utils/data_utils.py
import logging
from typing import Dict, Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def simulate_raw_data_from_processed(processed_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Convert processed/aggregated claim data back to raw format simulation.

    This function creates a simulation of the original raw data structure from
    aggregated claim-level data. It's used when we need to feed processed data
    back through the full pipeline for testing consistency.

    Args:
        processed_df: DataFrame with aggregated claim-level data

    Returns:
        Dictionary with 'claims', 'communications', and 'policies' DataFrames
        that simulate the original raw data structure
    """

    if processed_df.empty:
        logger.warning("Empty processed DataFrame provided")
        return {
            'claims': pd.DataFrame(),
            'communications': pd.DataFrame(),
            'policies': pd.DataFrame()
        }

    claims_data = []
    communications_data = []
    policies_data = []

    logger.info(f"Simulating raw data from {len(processed_df)} processed claims")

    for idx, row in processed_df.iterrows():
        claim_num = row.get('claimnumber', f'CLAIM_{idx}')
        policy_num = row.get('policynumber', f'POL_{idx}')

        # Simulate claims table
        claims_data.append({
            'claimnumber': claim_num,
            'policynumber': policy_num,
            'claimstatus': row.get('claimstatus', 'Open'),
            'product': row.get('product', 'Life Insurance'),
            # Include any other claim-level fields that might be needed
            'claim_date': row.get('claim_date', pd.Timestamp.now()),
            'amount': row.get('claim_amount', 100000)
        })

        # Simulate communications from aggregated text
        text_content = row.get('notetext_clean', 'Standard claim text')
        if pd.notna(text_content) and str(text_content).strip():
            # If we have multiple text strategies, create multiple communications
            text_fields = ['notetext_recent', 'notetext_initial', 'notetext_longest']
            comm_count = 0

            for text_field in text_fields:
                if text_field in row and pd.notna(row[text_field]):
                    # Create realistic communication dates (spread over time)
                    days_ago = comm_count * 5 + np.random.randint(0, 3)  # Add some randomness

                    communications_data.append({
                        'claimnumber': claim_num,
                        'notetext': str(row[text_field]),
                        'communication_date': pd.Timestamp.now() - pd.Timedelta(days=days_ago),
                        'communication_type': ['Initial', 'Review', 'Follow-up'][comm_count % 3],
                        'communication_id': f'{claim_num}_COMM_{comm_count + 1}'
                    })
                    comm_count += 1

            # If no specific text fields, use the main text
            if comm_count == 0:
                communications_data.append({
                    'claimnumber': claim_num,
                    'notetext': str(text_content),
                    'communication_date': pd.Timestamp.now(),
                    'communication_type': 'Review',
                    'communication_id': f'{claim_num}_COMM_1'
                })
        else:
            # Create at least one communication per claim for completeness
            communications_data.append({
                'claimnumber': claim_num,
                'notetext': 'Standard claim communication for processing',
                'communication_date': pd.Timestamp.now(),
                'communication_type': 'Initial',
                'communication_id': f'{claim_num}_COMM_1'
            })

        # Simulate policies table
        policies_data.append({
            'policynumber': policy_num,
            'sum_assured': row.get('sum_assured', 100000),
            'policy_type': row.get('policy_type', 'Term Life'),
            'premium': row.get('premium', 1000),
            'policy_start_date': row.get('policy_start_date', pd.Timestamp.now() - pd.Timedelta(days=365))
        })

    # Create DataFrames
    result = {
        'claims': pd.DataFrame(claims_data),
        'communications': pd.DataFrame(communications_data),
        'policies': pd.DataFrame(policies_data)
    }

    # Log summary
    logger.info(f"Simulated raw data structure:")
    logger.info(f"  Claims: {len(result['claims'])} records")
    logger.info(f"  Communications: {len(result['communications'])} records")
    logger.info(f"  Policies: {len(result['policies'])} records")

    return result


def prepare_test_data_from_csv(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Convert a single CSV DataFrame into the expected raw data format for the pipeline.

    This function is used when loading test data from CSV files that need to be
    converted to the multi-table format expected by the data processing pipeline.

    Args:
        df: DataFrame loaded from CSV file

    Returns:
        Dictionary with 'claims', 'communications', and 'policies' DataFrames
    """

    if df.empty:
        logger.warning("Empty DataFrame provided to prepare_test_data_from_csv")
        return {
            'claims': pd.DataFrame(),
            'communications': pd.DataFrame(),
            'policies': pd.DataFrame()
        }

    logger.info(f"Preparing test data from CSV with {len(df)} records")

    raw_data = {}

    # Extract claims data (basic claim information)
    claim_columns = ['claimnumber', 'policynumber', 'claimstatus', 'product', 'claim_date', 'amount']
    available_claim_cols = [col for col in claim_columns if col in df.columns]

    if available_claim_cols:
        claims_df = df[available_claim_cols].drop_duplicates()
        raw_data['claims'] = claims_df
        logger.info(f"Extracted claims data: {len(claims_df)} unique claims")
    else:
        # Create minimal claims structure
        raw_data['claims'] = pd.DataFrame({
            'claimnumber': df.index.astype(str).map(lambda x: f'CLAIM_{x}'),
            'policynumber': df.index.astype(str).map(lambda x: f'POL_{x}'),
            'claimstatus': 'Open',
            'product': 'Life Insurance'
        })
        logger.info("Created minimal claims structure from DataFrame index")

    # Extract communications (text data)
    text_columns = ['notetext', 'notetext_clean', 'communication_text', 'text', 'description']
    available_text_col = None

    for col in text_columns:
        if col in df.columns:
            available_text_col = col
            break

    if available_text_col:
        # Create communications dataframe
        communications_data = []
        for idx, row in df.iterrows():
            if pd.notna(row[available_text_col]) and str(row[available_text_col]).strip():
                communications_data.append({
                    'claimnumber': row.get('claimnumber', f'CLAIM_{idx}'),
                    'notetext': str(row[available_text_col]),
                    'communication_date': pd.Timestamp.now(),
                    'communication_type': 'Review',
                    'communication_id': f'COMM_{idx}_1'
                })

        if communications_data:
            raw_data['communications'] = pd.DataFrame(communications_data)
            logger.info(f"Extracted communications data: {len(communications_data)} communications")
        else:
            # Create dummy communications if no text found
            raw_data['communications'] = pd.DataFrame({
                'claimnumber': raw_data['claims']['claimnumber'].iloc[:1],
                'notetext': ['Standard claim under review'],
                'communication_date': [pd.Timestamp.now()],
                'communication_type': ['Initial'],
                'communication_id': ['COMM_DUMMY_1']
            })
            logger.warning("No valid text data found - created dummy communications")
    else:
        # Create minimal communications structure
        claim_sample_size = min(5, len(raw_data['claims']))
        raw_data['communications'] = pd.DataFrame({
            'claimnumber': raw_data['claims']['claimnumber'].iloc[:claim_sample_size],
            'notetext': ['Standard insurance claim text for testing'] * claim_sample_size,
            'communication_date': [pd.Timestamp.now()] * claim_sample_size,
            'communication_type': ['Review'] * claim_sample_size,
            'communication_id': [f'COMM_MIN_{i}' for i in range(claim_sample_size)]
        })
        logger.info("Created minimal communications structure")

    # Add policies if policy data exists
    policy_columns = ['policynumber', 'sum_assured', 'policy_type', 'premium', 'policy_start_date']
    available_policy_cols = [col for col in policy_columns if col in df.columns]

    if available_policy_cols:
        policies_df = df[available_policy_cols].drop_duplicates()
        raw_data['policies'] = policies_df
        logger.info(f"Extracted policies data: {len(policies_df)} unique policies")
    else:
        # Create minimal policies structure
        raw_data['policies'] = pd.DataFrame({
            'policynumber': raw_data['claims'].get('policynumber', raw_data['claims']['claimnumber']),
            'sum_assured': 100000,
            'policy_type': 'Term Life',
            'premium': 1000
        })
        logger.info("Created minimal policies structure")

    return raw_data


def validate_raw_data_structure(raw_data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """
    Validate that raw data has the expected structure for the pipeline.

    Args:
        raw_data: Dictionary of DataFrames representing raw data

    Returns:
        Validation results with issues and warnings
    """

    validation_result = {
        'is_valid': True,
        'issues': [],
        'warnings': [],
        'summary': {}
    }

    required_tables = ['claims', 'communications', 'policies']

    # Check required tables exist
    for table in required_tables:
        if table not in raw_data:
            validation_result['is_valid'] = False
            validation_result['issues'].append(f"Missing required table: {table}")
        elif raw_data[table].empty:
            validation_result['is_valid'] = False
            validation_result['issues'].append(f"Table {table} is empty")
        else:
            validation_result['summary'][table] = len(raw_data[table])

    # Check for required columns in each table
    required_columns = {
        'claims': ['claimnumber'],
        'communications': ['claimnumber', 'notetext'],
        'policies': ['policynumber']
    }

    for table, required_cols in required_columns.items():
        if table in raw_data and not raw_data[table].empty:
            missing_cols = [col for col in required_cols if col not in raw_data[table].columns]
            if missing_cols:
                validation_result['warnings'].append(f"Table {table} missing columns: {missing_cols}")

    # Check referential integrity
    if 'claims' in raw_data and 'communications' in raw_data:
        claims_ids = set(raw_data['claims']['claimnumber'])
        comm_claim_ids = set(raw_data['communications']['claimnumber'])

        orphaned_comms = comm_claim_ids - claims_ids
        if orphaned_comms:
            validation_result['warnings'].append(f"Communications with no matching claims: {len(orphaned_comms)}")

    return validation_result
