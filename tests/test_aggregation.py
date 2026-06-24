"""Tests for aggregation module."""

import pytest
import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.aggregation import (
    aggregate_bureau,
    aggregate_bureau_balance,
    aggregate_previous_application,
    aggregate_pos_cash_balance,
    aggregate_installments_payments,
    aggregate_credit_card_balance,
)


@pytest.fixture
def sample_bureau():
    """Create sample bureau data."""
    np.random.seed(42)
    n = 200
    return pd.DataFrame({
        "SK_ID_CURR": np.random.choice(range(50), n),
        "SK_ID_BUREAU": range(n),
        "CREDIT_ACTIVE": np.random.choice(["Active", "Closed", "Sold"], n),
        "CREDIT_TYPE": np.random.choice(["Consumer credit", "Credit card", "Mortgage"], n),
        "AMT_CREDIT_SUM": np.random.uniform(10000, 500000, n),
        "AMT_CREDIT_SUM_DEBT": np.random.uniform(0, 200000, n),
        "AMT_CREDIT_SUM_OVERDUE": np.random.uniform(0, 10000, n),
        "DAYS_CREDIT": np.random.randint(-3000, 0, n),
        "DAYS_CREDIT_ENDDATE": np.random.randint(-1000, 1000, n),
        "DAYS_CREDIT_UPDATE": np.random.randint(-500, 0, n),
        "AMT_ANNUITY": np.random.uniform(1000, 20000, n),
    })


@pytest.fixture
def sample_bureau_balance():
    """Create sample bureau balance data."""
    np.random.seed(42)
    n = 500
    return pd.DataFrame({
        "SK_ID_BUREAU": np.random.choice(range(200), n),
        "MONTHS_BALANCE": np.random.randint(-36, 0, n),
        "STATUS": np.random.choice(["0", "1", "2", "3", "C", "X"], n),
    })


@pytest.fixture
def sample_previous_application():
    """Create sample previous application data."""
    np.random.seed(42)
    n = 150
    return pd.DataFrame({
        "SK_ID_CURR": np.random.choice(range(50), n),
        "SK_ID_PREV": range(n),
        "NAME_CONTRACT_STATUS": np.random.choice(
            ["Approved", "Refused", "Canceled", "Unused offer"], n
        ),
        "NAME_CONTRACT_TYPE": np.random.choice(
            ["Cash loans", "Consumer loans", "Revolving loans"], n
        ),
        "AMT_CREDIT": np.random.uniform(10000, 1000000, n),
        "AMT_ANNUITY": np.random.uniform(1000, 50000, n),
        "AMT_GOODS_PRICE": np.random.uniform(10000, 800000, n),
        "DAYS_DECISION": np.random.randint(-2000, 0, n),
    })


@pytest.fixture
def sample_pos_cash():
    """Create sample POS cash balance data."""
    np.random.seed(42)
    n = 300
    return pd.DataFrame({
        "SK_ID_CURR": np.random.choice(range(50), n),
        "SK_ID_PREV": np.random.choice(range(150), n),
        "MONTHS_BALANCE": np.random.randint(-36, 0, n),
        "SK_DPD": np.random.choice([0, 0, 0, 1, 2, 5, 10], n),
        "CNT_INSTALMENT": np.random.randint(6, 60, n),
        "NAME_CONTRACT_STATUS": np.random.choice(
            ["Active", "Completed", "Signed"], n
        ),
    })


@pytest.fixture
def sample_installments():
    """Create sample installments data."""
    np.random.seed(42)
    n = 400
    return pd.DataFrame({
        "SK_ID_CURR": np.random.choice(range(50), n),
        "SK_ID_PREV": np.random.choice(range(150), n),
        "DAYS_INSTALMENT": np.random.randint(-1500, 0, n),
        "DAYS_ENTRY_PAYMENT": np.random.randint(-1500, 0, n),
        "AMT_INSTALMENT": np.random.uniform(1000, 30000, n),
        "AMT_PAYMENT": np.random.uniform(500, 35000, n),
    })


@pytest.fixture
def sample_credit_card():
    """Create sample credit card balance data."""
    np.random.seed(42)
    n = 300
    return pd.DataFrame({
        "SK_ID_CURR": np.random.choice(range(50), n),
        "SK_ID_PREV": np.random.choice(range(150), n),
        "MONTHS_BALANCE": np.random.randint(-36, 0, n),
        "AMT_BALANCE": np.random.uniform(0, 100000, n),
        "AMT_CREDIT_LIMIT_ACTUAL": np.random.uniform(50000, 500000, n),
        "AMT_DRAWINGS_CURRENT": np.random.uniform(0, 50000, n),
        "AMT_PAYMENT_CURRENT": np.random.uniform(0, 30000, n),
        "AMT_INST_MIN_REGULARITY": np.random.uniform(0, 10000, n),
        "SK_DPD": np.random.choice([0, 0, 0, 0, 1, 2, 5], n),
    })


class TestBureauAggregation:
    """Tests for bureau aggregation."""
    
    def test_output_shape(self, sample_bureau):
        result = aggregate_bureau(sample_bureau)
        # Should have one row per unique SK_ID_CURR
        assert len(result) == sample_bureau["SK_ID_CURR"].nunique()
    
    def test_required_columns(self, sample_bureau):
        result = aggregate_bureau(sample_bureau)
        required = [
            "total_previous_loans", "active_loans_count",
            "closed_loans_count", "overdue_credit_sum",
            "average_credit_amount", "max_credit_amount",
            "average_days_credit",
        ]
        for col in required:
            assert col in result.columns, f"Missing column: {col}"
    
    def test_loan_counts_consistent(self, sample_bureau):
        result = aggregate_bureau(sample_bureau)
        # Active + Closed should not exceed total (there may be "Sold" status)
        assert (result["active_loans_count"] + result["closed_loans_count"] <= result["total_previous_loans"]).all()


class TestBureauBalanceAggregation:
    """Tests for bureau balance aggregation."""
    
    def test_output_has_required_cols(self, sample_bureau, sample_bureau_balance):
        result = aggregate_bureau_balance(sample_bureau, sample_bureau_balance)
        required = ["average_dpd", "max_dpd", "delinquency_rate", "months_in_bureau"]
        for col in required:
            assert col in result.columns
    
    def test_delinquency_rate_bounded(self, sample_bureau, sample_bureau_balance):
        result = aggregate_bureau_balance(sample_bureau, sample_bureau_balance)
        assert (result["delinquency_rate"] >= 0).all()
        assert (result["delinquency_rate"] <= 1).all()


class TestPreviousApplicationAggregation:
    """Tests for previous application aggregation."""
    
    def test_required_columns(self, sample_previous_application):
        result = aggregate_previous_application(sample_previous_application)
        required = [
            "previous_application_count", "approved_application_count",
            "refused_application_count", "approval_rate",
            "average_previous_credit",
        ]
        for col in required:
            assert col in result.columns
    
    def test_approval_rate_bounded(self, sample_previous_application):
        result = aggregate_previous_application(sample_previous_application)
        assert (result["approval_rate"] >= 0).all()
        assert (result["approval_rate"] <= 1).all()


class TestPOSCashAggregation:
    """Tests for POS cash balance aggregation."""
    
    def test_required_columns(self, sample_pos_cash):
        result = aggregate_pos_cash_balance(sample_pos_cash)
        required = ["average_pos_dpd", "max_pos_dpd", "average_installments"]
        for col in required:
            assert col in result.columns
    
    def test_dpd_non_negative(self, sample_pos_cash):
        result = aggregate_pos_cash_balance(sample_pos_cash)
        assert (result["average_pos_dpd"] >= 0).all()


class TestInstallmentsAggregation:
    """Tests for installments payments aggregation."""
    
    def test_required_columns(self, sample_installments):
        result = aggregate_installments_payments(sample_installments)
        required = [
            "late_payment_count", "average_payment_delay",
            "maximum_payment_delay", "payment_completion_rate",
        ]
        for col in required:
            assert col in result.columns
    
    def test_late_count_non_negative(self, sample_installments):
        result = aggregate_installments_payments(sample_installments)
        assert (result["late_payment_count"] >= 0).all()


class TestCreditCardAggregation:
    """Tests for credit card balance aggregation."""
    
    def test_required_columns(self, sample_credit_card):
        result = aggregate_credit_card_balance(sample_credit_card)
        required = [
            "average_credit_utilization", "max_credit_utilization",
            "average_balance", "average_drawing_amount",
        ]
        for col in required:
            assert col in result.columns
    
    def test_utilization_non_negative(self, sample_credit_card):
        result = aggregate_credit_card_balance(sample_credit_card)
        assert (result["average_credit_utilization"] >= 0).all()
