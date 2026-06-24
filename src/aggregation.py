"""
Feature Aggregation module for Credit Risk Scoring Platform.
Builds customer-level aggregated features from supplementary tables.
"""

import numpy as np
import pandas as pd
from typing import Optional

from src.config import ID_COL
from src.utils import get_logger, timer

logger = get_logger(__name__)


@timer
def aggregate_bureau(bureau: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate bureau.csv features at customer level (SK_ID_CURR).
    
    Creates:
        - total_previous_loans: Count of bureau records
        - active_loans_count: Active credit count
        - closed_loans_count: Closed credit count
        - overdue_credit_sum: Sum of overdue amounts
        - average_credit_amount: Mean credit amount
        - max_credit_amount: Max credit amount
        - average_days_credit: Mean days since credit
    """
    agg = bureau.groupby(ID_COL).agg(
        total_previous_loans=(ID_COL, "count"),
        active_loans_count=("CREDIT_ACTIVE", lambda x: (x == "Active").sum()),
        closed_loans_count=("CREDIT_ACTIVE", lambda x: (x == "Closed").sum()),
        overdue_credit_sum=("AMT_CREDIT_SUM_OVERDUE", "sum"),
        average_credit_amount=("AMT_CREDIT_SUM", "mean"),
        max_credit_amount=("AMT_CREDIT_SUM", "max"),
        average_days_credit=("DAYS_CREDIT", "mean"),
        bureau_credit_sum_total=("AMT_CREDIT_SUM", "sum"),
        bureau_credit_sum_debt=("AMT_CREDIT_SUM_DEBT", "sum"),
        bureau_credit_type_count=("CREDIT_TYPE", "nunique"),
        bureau_days_credit_enddate_mean=("DAYS_CREDIT_ENDDATE", "mean"),
        bureau_days_credit_update_mean=("DAYS_CREDIT_UPDATE", "mean"),
        bureau_amt_annuity_mean=("AMT_ANNUITY", "mean"),
    ).reset_index()
    
    # Derived features
    agg["bureau_debt_ratio"] = agg["bureau_credit_sum_debt"] / (agg["bureau_credit_sum_total"] + 1)
    agg["bureau_active_ratio"] = agg["active_loans_count"] / (agg["total_previous_loans"] + 1)
    
    logger.info(f"Bureau aggregation: {agg.shape}")
    return agg


@timer
def aggregate_bureau_balance(bureau: pd.DataFrame, bureau_balance: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate bureau_balance.csv features at customer level.
    
    Creates:
        - average_dpd: Average days past due
        - max_dpd: Maximum days past due
        - delinquency_rate: Rate of delinquent months
        - months_in_bureau: Total months tracked
    """
    # Merge bureau_balance with bureau to get SK_ID_CURR
    bb = bureau_balance.merge(
        bureau[["SK_ID_BUREAU", ID_COL]],
        on="SK_ID_BUREAU",
        how="left"
    )
    
    # DPD features from STATUS column
    # STATUS: 0=DPD 0-29, 1=DPD 30-59, ..., 5=DPD 120+, C=closed, X=unknown
    status_map = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "C": 0, "X": 0}
    bb["STATUS_NUM"] = bb["STATUS"].map(status_map).fillna(0).astype(int)
    bb["IS_DELINQUENT"] = (bb["STATUS_NUM"] > 0).astype(int)
    
    agg = bb.groupby(ID_COL).agg(
        average_dpd=("STATUS_NUM", "mean"),
        max_dpd=("STATUS_NUM", "max"),
        delinquency_rate=("IS_DELINQUENT", "mean"),
        months_in_bureau=("MONTHS_BALANCE", "count"),
    ).reset_index()
    
    logger.info(f"Bureau balance aggregation: {agg.shape}")
    return agg


@timer
def aggregate_previous_application(prev_app: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate previous_application.csv features at customer level.
    
    Creates:
        - previous_application_count: Total applications
        - approved_application_count: Approved applications
        - refused_application_count: Refused applications
        - approval_rate: Approval ratio
        - average_previous_credit: Mean previous credit amount
    """
    agg = prev_app.groupby(ID_COL).agg(
        previous_application_count=(ID_COL, "count"),
        approved_application_count=("NAME_CONTRACT_STATUS", lambda x: (x == "Approved").sum()),
        refused_application_count=("NAME_CONTRACT_STATUS", lambda x: (x == "Refused").sum()),
        average_previous_credit=("AMT_CREDIT", "mean"),
    ).reset_index()
    
    agg["approval_rate"] = agg["approved_application_count"] / (agg["previous_application_count"] + 1)
    
    # Additional features
    prev_extra = prev_app.groupby(ID_COL).agg(
        prev_avg_annuity=("AMT_ANNUITY", "mean"),
        prev_max_credit=("AMT_CREDIT", "max"),
        prev_avg_goods_price=("AMT_GOODS_PRICE", "mean"),
        prev_days_decision_mean=("DAYS_DECISION", "mean"),
        prev_contract_type_count=("NAME_CONTRACT_TYPE", "nunique"),
    ).reset_index()
    
    agg = agg.merge(prev_extra, on=ID_COL, how="left")
    
    logger.info(f"Previous application aggregation: {agg.shape}")
    return agg


@timer
def aggregate_pos_cash_balance(pos_cash: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate POS_CASH_balance.csv features at customer level.
    
    Creates:
        - average_pos_dpd: Average DPD on POS loans
        - max_pos_dpd: Maximum DPD on POS loans
        - average_installments: Average installment count
    """
    agg = pos_cash.groupby(ID_COL).agg(
        average_pos_dpd=("SK_DPD", "mean"),
        max_pos_dpd=("SK_DPD", "max"),
        average_installments=("CNT_INSTALMENT", "mean"),
        pos_months_count=("MONTHS_BALANCE", "count"),
        pos_completed_count=("NAME_CONTRACT_STATUS", lambda x: (x == "Completed").sum()),
    ).reset_index()
    
    agg["pos_completion_rate"] = agg["pos_completed_count"] / (agg["pos_months_count"] + 1)
    
    logger.info(f"POS cash balance aggregation: {agg.shape}")
    return agg


@timer
def aggregate_installments_payments(installments: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate installments_payments.csv features at customer level.
    
    Creates:
        - late_payment_count: Number of late payments
        - average_payment_delay: Mean delay in days
        - maximum_payment_delay: Max delay in days
        - payment_completion_rate: Ratio of paid vs expected
    """
    # Payment delay: positive means late
    installments = installments.copy()
    installments["PAYMENT_DELAY"] = installments["DAYS_ENTRY_PAYMENT"] - installments["DAYS_INSTALMENT"]
    installments["IS_LATE"] = (installments["PAYMENT_DELAY"] > 0).astype(int)
    installments["PAYMENT_DIFF"] = installments["AMT_PAYMENT"] - installments["AMT_INSTALMENT"]
    
    agg = installments.groupby(ID_COL).agg(
        late_payment_count=("IS_LATE", "sum"),
        average_payment_delay=("PAYMENT_DELAY", "mean"),
        maximum_payment_delay=("PAYMENT_DELAY", "max"),
        installments_total_count=(ID_COL, "count"),
        avg_payment_amount=("AMT_PAYMENT", "mean"),
        avg_instalment_amount=("AMT_INSTALMENT", "mean"),
    ).reset_index()
    
    agg["payment_completion_rate"] = (
        agg["avg_payment_amount"] / (agg["avg_instalment_amount"] + 1)
    )
    agg["late_payment_rate"] = agg["late_payment_count"] / (agg["installments_total_count"] + 1)
    
    logger.info(f"Installments payments aggregation: {agg.shape}")
    return agg


@timer
def aggregate_credit_card_balance(cc_balance: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate credit_card_balance.csv features at customer level.
    
    Creates:
        - average_credit_utilization: Mean balance/limit ratio
        - max_credit_utilization: Max balance/limit ratio
        - average_balance: Mean balance
        - average_drawing_amount: Mean drawing amount
    """
    cc = cc_balance.copy()
    # Credit utilization = balance / credit limit
    cc["CREDIT_UTILIZATION"] = cc["AMT_BALANCE"] / (cc["AMT_CREDIT_LIMIT_ACTUAL"] + 1)
    
    agg = cc.groupby(ID_COL).agg(
        average_credit_utilization=("CREDIT_UTILIZATION", "mean"),
        max_credit_utilization=("CREDIT_UTILIZATION", "max"),
        average_balance=("AMT_BALANCE", "mean"),
        average_drawing_amount=("AMT_DRAWINGS_CURRENT", "mean"),
        cc_months_count=("MONTHS_BALANCE", "count"),
        cc_avg_payment=("AMT_PAYMENT_CURRENT", "mean"),
        cc_min_payment_mean=("AMT_INST_MIN_REGULARITY", "mean"),
        cc_dpd_mean=("SK_DPD", "mean"),
        cc_dpd_max=("SK_DPD", "max"),
    ).reset_index()
    
    logger.info(f"Credit card balance aggregation: {agg.shape}")
    return agg


@timer
def build_feature_matrix(
    application: pd.DataFrame,
    bureau: pd.DataFrame,
    bureau_balance: pd.DataFrame,
    prev_app: pd.DataFrame,
    pos_cash: pd.DataFrame,
    installments: pd.DataFrame,
    cc_balance: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build complete feature matrix by merging all aggregated features.
    
    Args:
        application: Main application data (train or test)
        bureau: Bureau data
        bureau_balance: Bureau balance data
        prev_app: Previous application data
        pos_cash: POS cash balance data
        installments: Installments payments data
        cc_balance: Credit card balance data
        
    Returns:
        Complete feature matrix with all aggregated features
    """
    logger.info("Building complete feature matrix...")
    
    # Start with application features
    result = application.copy()
    
    # Aggregate and merge each supplementary table
    bureau_agg = aggregate_bureau(bureau)
    bureau_bal_agg = aggregate_bureau_balance(bureau, bureau_balance)
    prev_agg = aggregate_previous_application(prev_app)
    pos_agg = aggregate_pos_cash_balance(pos_cash)
    inst_agg = aggregate_installments_payments(installments)
    cc_agg = aggregate_credit_card_balance(cc_balance)
    
    # Merge all
    result = result.merge(bureau_agg, on=ID_COL, how="left")
    result = result.merge(bureau_bal_agg, on=ID_COL, how="left")
    result = result.merge(prev_agg, on=ID_COL, how="left")
    result = result.merge(pos_agg, on=ID_COL, how="left")
    result = result.merge(inst_agg, on=ID_COL, how="left")
    result = result.merge(cc_agg, on=ID_COL, how="left")
    
    # Replace infinities
    result.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    logger.info(f"Final feature matrix: {result.shape}")
    return result
