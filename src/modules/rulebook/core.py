"""
Claims Rulebook Core System
Defines the foundational rule engine for insurance claims processing
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, Any, Callable, List, Optional, Set
import json
from pathlib import Path

logger = logging.getLogger(__name__)


class RuleType(Enum):
    """Types of rules in the claims processing system"""
    HARD_REJECT = "hard_reject"  # Automatic rejection, overrides ML
    HARD_APPROVE = "hard_approve"  # Automatic approval, overrides ML
    SOFT_FEATURE = "soft_feature"  # Adds features for ML model
    OVERRIDE = "override"  # Overrides ML prediction based on conditions


class RulePriority(Enum):
    """Rule execution priority levels"""
    CRITICAL = 1  # Executed first (regulatory, legal)
    HIGH = 2  # High priority business rules
    MEDIUM = 3  # Standard business rules
    LOW = 4  # Nice-to-have rules


class RuleStatus(Enum):
    """Rule activation status"""
    ACTIVE = "active"
    INACTIVE = "inactive"
    TESTING = "testing"  # A/B testing mode
    DEPRECATED = "deprecated"


@dataclass
class Rule:
    """
    Represents a single business rule in the claims processing system

    Attributes:
        rule_id: Unique identifier for the rule
        name: Human-readable rule name
        description: Detailed description of what the rule does
        rule_type: Type of rule (HARD_REJECT, HARD_APPROVE, SOFT_FEATURE, OVERRIDE)
        priority: Execution priority
        condition: Callable that evaluates if rule should fire
        action: Callable that defines what happens when rule fires
        rationale: Business justification for the rule
        created_by: Who created the rule
        created_date: When rule was created
        last_modified: Last modification date
        tags: Categorization tags
        status: Current activation status
        metadata: Additional rule metadata
    """
    rule_id: str
    name: str
    description: str
    rule_type: RuleType
    priority: RulePriority
    condition: Callable[[Dict[str, Any]], bool]
    action: Callable[[Dict[str, Any]], Dict[str, Any]]
    rationale: str
    created_by: str
    created_date: str
    last_modified: str
    tags: List[str] = field(default_factory=list)
    status: RuleStatus = RuleStatus.ACTIVE
    metadata: Dict[str, Any] = field(default_factory=dict)
    required_features: List[str] = field(default_factory=list)

    # Statistics tracking
    times_evaluated: int = 0
    times_triggered: int = 0
    last_triggered: Optional[str] = None

    def __post_init__(self):
        """Validate rule after initialization"""
        if not self.rule_id:
            raise ValueError("Rule must have a rule_id")
        if not callable(self.condition):
            raise ValueError("Rule condition must be callable")
        if not callable(self.action):
            raise ValueError("Rule action must be callable")

    def validate_data(self, data: Dict[str, Any]) -> tuple[bool, List[str]]:
        """
        Validate that required features are present in data

        Args:
            data: Claim data dictionary

        Returns:
            Tuple of (is_valid, missing_features)
        """
        if not self.required_features:
            return True, []

        missing = [f for f in self.required_features if f not in data]

        if missing:
            logger.warning(
                f"Rule {self.rule_id} missing required features: {missing}"
            )

        return len(missing) == 0, missing

    def evaluate(self, data: Dict[str, Any]) -> bool:
        """
        Evaluate if rule condition is met

        Args:
            data: Data to evaluate rule against

        Returns:
            True if condition is met, False otherwise
        """
        try:
            self.times_evaluated += 1

            # ADD VALIDATION CHECK
            is_valid, missing = self.validate_data(data)
            if not is_valid:
                logger.debug(
                    f"Rule {self.rule_id} skipped - missing features: {missing}"
                )
                return False

            result = self.condition(data)

            if result:
                self.times_triggered += 1
                self.last_triggered = datetime.now().isoformat()

            return result
        except Exception as e:
            logger.error(f"Error evaluating rule {self.rule_id}: {e}")
            return False

    def execute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute rule action

        Args:
            data: Data to execute action on

        Returns:
            Dictionary with action results
        """
        try:
            result = self.action(data)
            result['rule_id'] = self.rule_id
            result['rule_name'] = self.name
            result['rule_type'] = self.rule_type.value
            result['timestamp'] = datetime.now().isoformat()
            return result
        except Exception as e:
            logger.error(f"Error executing rule {self.rule_id}: {e}")
            return {
                'error': str(e),
                'rule_id': self.rule_id,
                'rule_name': self.name
            }

    def to_dict(self) -> Dict[str, Any]:
        """Convert rule to dictionary (excluding callables)"""
        return {
            'rule_id': self.rule_id,
            'name': self.name,
            'description': self.description,
            'rule_type': self.rule_type.value,
            'priority': self.priority.value,
            'rationale': self.rationale,
            'created_by': self.created_by,
            'created_date': self.created_date,
            'last_modified': self.last_modified,
            'tags': self.tags,
            'status': self.status.value,
            'metadata': self.metadata,
            'statistics': {
                'times_evaluated': self.times_evaluated,
                'times_triggered': self.times_triggered,
                'last_triggered': self.last_triggered,
                'trigger_rate': self.times_triggered / max(self.times_evaluated, 1)
            }
        }


class ClaimsRulebook:
    """
    Manages the complete set of business rules for claims processing
    """

    def __init__(self):
        """Initialize empty rulebook"""
        self.rules: Dict[RuleType, List[Rule]] = {
            RuleType.HARD_REJECT: [],
            RuleType.HARD_APPROVE: [],
            RuleType.SOFT_FEATURE: [],
            RuleType.OVERRIDE: []
        }
        self.rule_index: Dict[str, Rule] = {}  # Fast lookup by rule_id
        self.created_at = datetime.now().isoformat()
        self.last_modified = self.created_at

    def add_rule(self, rule: Rule):
        """
        Add a rule to the rulebook

        Args:
            rule: Rule to add
        """
        if rule.rule_id in self.rule_index:
            logger.warning(f"Rule {rule.rule_id} already exists, replacing")
            self.remove_rule(rule.rule_id)

        self.rules[rule.rule_type].append(rule)
        self.rule_index[rule.rule_id] = rule
        self.last_modified = datetime.now().isoformat()

        logger.info(f"Added rule {rule.rule_id}: {rule.name} ({rule.rule_type.value})")

    def remove_rule(self, rule_id: str):
        """Remove a rule from the rulebook"""
        if rule_id not in self.rule_index:
            logger.warning(f"Rule {rule_id} not found")
            return

        rule = self.rule_index[rule_id]
        self.rules[rule.rule_type].remove(rule)
        del self.rule_index[rule_id]
        self.last_modified = datetime.now().isoformat()

        logger.info(f"Removed rule {rule_id}")

    def get_rule(self, rule_id: str) -> Optional[Rule]:
        """Get a specific rule by ID"""
        return self.rule_index.get(rule_id)

    def get_rules_by_type(self, rule_type: RuleType) -> List[Rule]:
        """Get all rules of a specific type"""
        return [r for r in self.rules[rule_type] if r.status == RuleStatus.ACTIVE]

    def get_rules_by_tag(self, tag: str) -> List[Rule]:
        """Get all rules with a specific tag"""
        return [rule for rule in self.rule_index.values()
                if tag in rule.tags and rule.status == RuleStatus.ACTIVE]

    def apply_hard_rejects(self, claim_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Apply hard reject rules (highest priority)

        Returns:
            Rejection result if any rule triggers, None otherwise
        """
        rules = sorted(self.get_rules_by_type(RuleType.HARD_REJECT),
                       key=lambda r: r.priority.value)

        for rule in rules:
            if rule.evaluate(claim_data):
                logger.info(f"Hard reject rule triggered: {rule.rule_id}")
                return rule.execute(claim_data)

        return None

    def apply_hard_approves(self, claim_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Apply hard approve rules

        Returns:
            Approval result if any rule triggers, None otherwise
        """
        rules = sorted(self.get_rules_by_type(RuleType.HARD_APPROVE),
                       key=lambda r: r.priority.value)

        for rule in rules:
            if rule.evaluate(claim_data):
                logger.info(f"Hard approve rule triggered: {rule.rule_id}")
                return rule.execute(claim_data)

        return None

    def apply_soft_features(self, claim_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply soft feature rules to enhance data for ML model

        Returns:
            Dictionary of additional features
        """
        enhanced_features = {}
        rules = sorted(self.get_rules_by_type(RuleType.SOFT_FEATURE),
                       key=lambda r: r.priority.value)

        for rule in rules:
            if rule.evaluate(claim_data):
                result = rule.execute(claim_data)
                # Merge features, excluding metadata
                for key, value in result.items():
                    if key not in ['rule_id', 'rule_name', 'rule_type', 'timestamp']:
                        enhanced_features[key] = value

        return enhanced_features

    def apply_overrides(self, claim_data: Dict[str, Any],
                        ml_prediction: Dict[str, Any],
                        enhanced_features: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Apply override rules that can change ML predictions

        Args:
            claim_data: Original claim data
            ml_prediction: ML model prediction
            enhanced_features: Features from soft rules

        Returns:
            Override decision if any rule triggers, None otherwise
        """
        # Combine all data for override evaluation
        combined_data = {
            'claim_data': claim_data,
            'ml_prediction': ml_prediction,
            'enhanced_features': enhanced_features
        }

        rules = sorted(self.get_rules_by_type(RuleType.OVERRIDE),
                       key=lambda r: r.priority.value)

        for rule in rules:
            if rule.evaluate(combined_data):
                logger.info(f"Override rule triggered: {rule.rule_id}")
                return rule.execute(combined_data)

        return None

    def process_claim(self, claim_data: Dict[str, Any],
                      ml_prediction: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Complete rule processing pipeline for a claim

        Args:
            claim_data: Claim information
            ml_prediction: Optional ML model prediction

        Returns:
            Final decision with metadata
        """
        result = {
            'claim_id': claim_data.get('claimnumber', 'unknown'),
            'timestamp': datetime.now().isoformat(),
            'rules_applied': [],
            'decision_source': None
        }

        # Step 1: Check hard rejects (critical priority)
        hard_reject = self.apply_hard_rejects(claim_data)
        if hard_reject:
            result.update(hard_reject)
            result['decision_source'] = 'hard_reject_rule'
            result['rules_applied'].append(hard_reject['rule_id'])
            return result

        # Step 2: Check hard approves (high priority)
        hard_approve = self.apply_hard_approves(claim_data)
        if hard_approve:
            result.update(hard_approve)
            result['decision_source'] = 'hard_approve_rule'
            result['rules_applied'].append(hard_approve['rule_id'])
            return result

        # Step 3: Apply soft features (for ML model)
        enhanced_features = self.apply_soft_features(claim_data)
        result['enhanced_features'] = enhanced_features

        # Track which soft rules triggered
        for rule in self.get_rules_by_type(RuleType.SOFT_FEATURE):
            if rule.last_triggered and rule.times_triggered > 0:
                result['rules_applied'].append(rule.rule_id)

        # Step 4: If ML prediction exists, check for overrides
        if ml_prediction:
            override = self.apply_overrides(claim_data, ml_prediction, enhanced_features)
            if override:
                result.update(override)
                result['decision_source'] = 'override_rule'
                result['rules_applied'].append(override['rule_id'])
                return result

            # No override, use ML prediction
            result.update(ml_prediction)
            result['decision_source'] = 'ml_model'
        else:
            # No ML prediction, route to manual review
            result['decision'] = 'manual_review'
            result['reason'] = 'No ML prediction available and no hard rules triggered'
            result['decision_source'] = 'default_manual_review'

        return result

    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive statistics about rule usage"""
        stats = {
            'total_rules': len(self.rule_index),
            'rules_by_type': {rt.value: len(self.rules[rt]) for rt in RuleType},
            'rules_by_status': {},
            'most_triggered_rules': [],
            'never_triggered_rules': [],
            'created_at': self.created_at,
            'last_modified': self.last_modified
        }

        # Status breakdown
        for status in RuleStatus:
            stats['rules_by_status'][status.value] = sum(
                1 for r in self.rule_index.values() if r.status == status
            )

        # Most triggered rules
        triggered_rules = sorted(
            self.rule_index.values(),
            key=lambda r: r.times_triggered,
            reverse=True
        )[:10]

        stats['most_triggered_rules'] = [
            {
                'rule_id': r.rule_id,
                'name': r.name,
                'times_triggered': r.times_triggered,
                'trigger_rate': r.times_triggered / max(r.times_evaluated, 1)
            }
            for r in triggered_rules
        ]

        # Never triggered rules
        stats['never_triggered_rules'] = [
            {'rule_id': r.rule_id, 'name': r.name}
            for r in self.rule_index.values()
            if r.times_evaluated > 10 and r.times_triggered == 0
        ]

        return stats

    def export_rules(self, output_path: str):
        """Export rulebook to JSON (excluding callables)"""
        export_data = {
            'created_at': self.created_at,
            'last_modified': self.last_modified,
            'rules': [rule.to_dict() for rule in self.rule_index.values()],
            'statistics': self.get_statistics()
        }

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, 'w') as f:
            json.dump(export_data, f, indent=2)

        logger.info(f"Rulebook exported to {output_path}")

    def generate_documentation(self, output_path: str):
        """Generate HTML documentation for all rules"""
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>Claims Processing Rulebook</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; line-height: 1.6; }}
                .rule {{ border: 1px solid #ddd; padding: 15px; margin: 15px 0; border-radius: 5px; }}
                .rule-header {{ background: #f4f4f4; padding: 10px; margin: -15px -15px 15px -15px; border-radius: 5px 5px 0 0; }}
                .hard-reject {{ border-left: 5px solid #dc3545; }}
                .hard-approve {{ border-left: 5px solid #28a745; }}
                .soft-feature {{ border-left: 5px solid #007bff; }}
                .override {{ border-left: 5px solid #ffc107; }}
                .tag {{ display: inline-block; background: #e9ecef; padding: 3px 8px; margin: 2px; border-radius: 3px; font-size: 0.85em; }}
                .stats {{ background: #f8f9fa; padding: 10px; margin: 10px 0; border-radius: 5px; }}
            </style>
        </head>
        <body>
            <h1>Claims Processing Rulebook</h1>
            <p><strong>Last Updated:</strong> {self.last_modified}</p>
            <p><strong>Total Rules:</strong> {len(self.rule_index)}</p>
        """

        for rule_type in RuleType:
            rules = self.rules[rule_type]
            if not rules:
                continue

            html += f"""
            <h2>{rule_type.value.replace('_', ' ').title()} Rules ({len(rules)})</h2>
            """

            for rule in sorted(rules, key=lambda r: r.priority.value):
                html += f"""
                <div class="rule {rule_type.value.replace('_', '-')}">
                    <div class="rule-header">
                        <strong>{rule.rule_id}: {rule.name}</strong>
                        <span style="float: right;">Priority: {rule.priority.name}</span>
                    </div>
                    <p><strong>Description:</strong> {rule.description}</p>
                    <p><strong>Rationale:</strong> {rule.rationale}</p>
                    <p><strong>Created by:</strong> {rule.created_by} on {rule.created_date}</p>
                    <div>
                        <strong>Tags:</strong>
                        {''.join([f'<span class="tag">{tag}</span>' for tag in rule.tags])}
                    </div>
                    <div class="stats">
                        <strong>Statistics:</strong>
                        Evaluated: {rule.times_evaluated} | 
                        Triggered: {rule.times_triggered} | 
                        Trigger Rate: {rule.times_triggered / max(rule.times_evaluated, 1):.1%}
                    </div>
                </div>
                """

        html += """
        </body>
        </html>
        """

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(html)

        logger.info(f"Documentation generated at {output_path}")