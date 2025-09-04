"""
Cost Analysis Module for OCR Benchmarking Framework

This module implements comprehensive cost analysis including TCO calculations,
break-even analysis, and cost modeling for different OCR approaches.
"""

import logging
import json
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import datetime
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import FuncFormatter
from config_manager import get_logger


logger = get_logger(__name__)


class CostAnalyzer:
    """
    Analyzes and compares costs of different OCR approaches.

    Supports:
    - Cloud API pricing models with volume tiers
    - Self-hosted infrastructure costs
    - Total Cost of Ownership (TCO) analysis
    - Break-even point calculations
    - Sensitivity analysis
    """

    def __init__(self):
        """Initialize cost analyzer."""
        self.cost_models = {}
        self.analysis_results = {}

    def add_cloud_api_cost_model(
        self,
        name: str,
        cost_per_page: float,
        volume_tiers: Optional[Dict[int, float]] = None,
        setup_fee: float = 0.0,
        monthly_fee: float = 0.0,
        rate_limit_rpm: Optional[int] = None,
        rate_limit_daily: Optional[int] = None,
    ):
        """
        Add cost model for cloud API service.

        Args:
            name: Name of the approach
            cost_per_page: Base cost per page processed
            volume_tiers: Optional volume discount tiers {threshold: discounted_price}
            setup_fee: One-time setup fee
            monthly_fee: Fixed monthly fee
            rate_limit_rpm: Requests per minute limit
            rate_limit_daily: Daily request limit
        """
        self.cost_models[name] = {
            "type": "cloud_api",
            "cost_per_page": cost_per_page,
            "volume_tiers": volume_tiers or {},
            "setup_fee": setup_fee,
            "monthly_fee": monthly_fee,
            "rate_limit_rpm": rate_limit_rpm,
            "rate_limit_daily": rate_limit_daily,
        }

        logger.info(
            f"Added cloud API cost model for {name}: ${cost_per_page:.4f} per page"
        )

    def add_self_hosted_cost_model(
        self,
        name: str,
        setup_cost: float,
        monthly_operational_cost: float,
        developer_hours: float,
        hourly_rate: float = 50.0,
        hardware_depreciation_months: int = 36,
        maintenance_hours_per_month: float = 4.0,
    ):
        """
        Add cost model for self-hosted solution.

        Args:
            name: Name of the approach
            setup_cost: One-time setup and deployment cost
            monthly_operational_cost: Monthly infrastructure costs (hosting, electricity, etc.)
            developer_hours: Initial development and setup time required
            hourly_rate: Developer hourly rate
            hardware_depreciation_months: Hardware depreciation period
            maintenance_hours_per_month: Ongoing maintenance time per month
        """
        self.cost_models[name] = {
            "type": "self_hosted",
            "setup_cost": setup_cost,
            "monthly_operational_cost": monthly_operational_cost,
            "developer_cost": developer_hours * hourly_rate,
            "hourly_rate": hourly_rate,
            "hardware_depreciation_months": hardware_depreciation_months,
            "maintenance_hours_per_month": maintenance_hours_per_month,
        }

        logger.info(
            f"Added self-hosted cost model for {name}: ${setup_cost:.2f} setup, ${monthly_operational_cost:.2f}/month"
        )

    def add_hybrid_cost_model(
        self,
        name: str,
        primary_approach: str,
        fallback_approach: str,
        fallback_rate: float = 0.1,
        switching_cost: float = 0.0,
    ):
        """
        Add cost model for hybrid approach that combines two methods.

        Args:
            name: Name of the hybrid approach
            primary_approach: Name of primary approach
            fallback_approach: Name of fallback approach
            fallback_rate: Proportion of documents processed by fallback
            switching_cost: Additional cost per switch between approaches
        """
        if (
            primary_approach not in self.cost_models
            or fallback_approach not in self.cost_models
        ):
            raise ValueError("Primary and fallback approaches must be added first")

        self.cost_models[name] = {
            "type": "hybrid",
            "primary_approach": primary_approach,
            "fallback_approach": fallback_approach,
            "fallback_rate": fallback_rate,
            "switching_cost": switching_cost,
        }

        logger.info(
            f"Added hybrid cost model for {name}: {primary_approach} + {fallback_approach}"
        )

    def calculate_tco(
        self, approach_name: str, monthly_volume: int, time_horizon_months: int = 12
    ) -> Dict[str, float]:
        """
        Calculate Total Cost of Ownership for an approach.

        Args:
            approach_name: Name of the approach
            monthly_volume: Documents processed per month
            time_horizon_months: Time period for TCO calculation

        Returns:
            TCO breakdown with setup, operational, and total costs
        """
        if approach_name not in self.cost_models:
            logger.error(f"Cost model not found for {approach_name}")
            return {}

        model = self.cost_models[approach_name]

        if model["type"] == "cloud_api":
            return self._calculate_cloud_api_tco(
                model, monthly_volume, time_horizon_months
            )
        elif model["type"] == "self_hosted":
            return self._calculate_self_hosted_tco(
                model, monthly_volume, time_horizon_months
            )
        elif model["type"] == "hybrid":
            return self._calculate_hybrid_tco(
                model, monthly_volume, time_horizon_months
            )

        return {}

    def _calculate_cloud_api_tco(
        self, model: Dict, monthly_volume: int, time_horizon_months: int
    ) -> Dict[str, float]:
        """Calculate TCO for cloud API approach."""
        # Calculate monthly processing cost
        monthly_processing_cost = self._calculate_cloud_api_monthly_cost(
            model, monthly_volume
        )

        # Calculate total costs
        setup_cost = model.get("setup_fee", 0.0)
        monthly_fee = model.get("monthly_fee", 0.0)
        total_monthly_cost = monthly_processing_cost + monthly_fee
        total_operational_cost = total_monthly_cost * time_horizon_months
        total_cost = setup_cost + total_operational_cost

        total_documents = monthly_volume * time_horizon_months
        cost_per_document = total_cost / total_documents if total_documents > 0 else 0

        return {
            "setup_cost": setup_cost,
            "monthly_processing_cost": monthly_processing_cost,
            "monthly_fee": monthly_fee,
            "total_monthly_cost": total_monthly_cost,
            "total_operational_cost": total_operational_cost,
            "total_cost": total_cost,
            "cost_per_document": cost_per_document,
            "time_horizon_months": time_horizon_months,
            "monthly_volume": monthly_volume,
        }

    def _calculate_self_hosted_tco(
        self, model: Dict, monthly_volume: int, time_horizon_months: int
    ) -> Dict[str, float]:
        """Calculate TCO for self-hosted approach."""
        setup_cost = model["setup_cost"] + model["developer_cost"]
        monthly_operational = model["monthly_operational_cost"]

        # Add ongoing maintenance costs
        maintenance_cost_per_month = (
            model["maintenance_hours_per_month"] * model["hourly_rate"]
        )
        total_monthly_cost = monthly_operational + maintenance_cost_per_month

        # Hardware depreciation
        hardware_depreciation_per_month = (
            setup_cost / model["hardware_depreciation_months"]
        )

        total_operational_cost = total_monthly_cost * time_horizon_months
        total_cost = setup_cost + total_operational_cost

        total_documents = monthly_volume * time_horizon_months
        cost_per_document = (
            total_cost / total_documents if total_documents > 0 else float("inf")
        )

        return {
            "setup_cost": setup_cost,
            "developer_cost": model["developer_cost"],
            "monthly_operational_cost": monthly_operational,
            "maintenance_cost_per_month": maintenance_cost_per_month,
            "hardware_depreciation_per_month": hardware_depreciation_per_month,
            "total_monthly_cost": total_monthly_cost,
            "total_operational_cost": total_operational_cost,
            "total_cost": total_cost,
            "cost_per_document": cost_per_document,
            "time_horizon_months": time_horizon_months,
            "monthly_volume": monthly_volume,
        }

    def _calculate_hybrid_tco(
        self, model: Dict, monthly_volume: int, time_horizon_months: int
    ) -> Dict[str, float]:
        """Calculate TCO for hybrid approach."""
        primary_approach = model["primary_approach"]
        fallback_approach = model["fallback_approach"]
        fallback_rate = model["fallback_rate"]
        switching_cost = model["switching_cost"]

        # Calculate volume split
        primary_volume = int(monthly_volume * (1 - fallback_rate))
        fallback_volume = monthly_volume - primary_volume

        # Calculate costs for each approach
        primary_tco = self.calculate_tco(
            primary_approach, primary_volume, time_horizon_months
        )
        fallback_tco = self.calculate_tco(
            fallback_approach, fallback_volume, time_horizon_months
        )

        if not primary_tco or not fallback_tco:
            return {}

        # Calculate switching costs
        total_switches = fallback_volume * time_horizon_months
        total_switching_cost = total_switches * switching_cost

        # Combine costs
        total_cost = (
            primary_tco["total_cost"]
            + fallback_tco["total_cost"]
            + total_switching_cost
        )
        total_documents = monthly_volume * time_horizon_months
        cost_per_document = total_cost / total_documents if total_documents > 0 else 0

        return {
            "primary_approach": primary_approach,
            "fallback_approach": fallback_approach,
            "primary_volume_per_month": primary_volume,
            "fallback_volume_per_month": fallback_volume,
            "primary_cost": primary_tco["total_cost"],
            "fallback_cost": fallback_tco["total_cost"],
            "switching_cost": total_switching_cost,
            "total_cost": total_cost,
            "cost_per_document": cost_per_document,
            "time_horizon_months": time_horizon_months,
            "monthly_volume": monthly_volume,
        }

    def _calculate_cloud_api_monthly_cost(
        self, model: Dict, monthly_volume: int
    ) -> float:
        """Calculate monthly cost for cloud API with volume tiers."""
        base_cost = model["cost_per_page"]
        volume_tiers = model["volume_tiers"]

        if not volume_tiers:
            return monthly_volume * base_cost

        # Apply volume tiers
        remaining_volume = monthly_volume
        total_cost = 0.0

        # Sort tiers by volume threshold
        sorted_tiers = sorted(volume_tiers.items())

        # Apply base rate to first tier
        if sorted_tiers:
            first_threshold = sorted_tiers[0][0]
            first_tier_volume = min(remaining_volume, first_threshold)
            total_cost += first_tier_volume * base_cost
            remaining_volume -= first_tier_volume
        else:
            return monthly_volume * base_cost

        # Apply subsequent tiers
        for i, (threshold, tier_cost) in enumerate(sorted_tiers):
            if remaining_volume <= 0:
                break

            # Calculate volume for this tier
            if i == len(sorted_tiers) - 1:
                # Last tier, use all remaining volume
                tier_volume = remaining_volume
            else:
                # Calculate tier volume range
                prev_threshold = sorted_tiers[i - 1][0] if i > 0 else 0
                tier_volume = min(remaining_volume, threshold - prev_threshold)

            total_cost += tier_volume * tier_cost
            remaining_volume -= tier_volume

        return total_cost

    def check_rate_limit_feasibility(
        self, approach_name: str, monthly_volume: int
    ) -> Dict[str, Any]:
        """
        Check if monthly volume is feasible given API rate limits.

        Args:
            approach_name: Name of the approach
            monthly_volume: Target monthly volume

        Returns:
            Feasibility analysis with recommendations
        """
        if approach_name not in self.cost_models:
            return {"error": f"Cost model not found for {approach_name}"}

        model = self.cost_models[approach_name]

        if model["type"] != "cloud_api":
            return {
                "feasible": True,
                "reason": "No rate limits for self-hosted solutions",
            }

        rate_limit_rpm = model.get("rate_limit_rpm")
        rate_limit_daily = model.get("rate_limit_daily")

        analysis = {
            "approach_name": approach_name,
            "monthly_volume": monthly_volume,
            "feasible": True,
            "constraints": [],
            "recommendations": [],
        }

        # Check daily rate limit
        if rate_limit_daily:
            daily_volume = monthly_volume / 30.44  # Average days per month
            if daily_volume > rate_limit_daily:
                analysis["feasible"] = False
                analysis["constraints"].append(
                    {
                        "type": "daily_rate_limit",
                        "limit": rate_limit_daily,
                        "required": daily_volume,
                        "excess": daily_volume - rate_limit_daily,
                    }
                )

        # Check minute rate limit (assuming even distribution)
        if rate_limit_rpm:
            # Calculate required RPM for even distribution over business hours (8 hours/day)
            business_minutes_per_month = 30.44 * 8 * 60  # ~14,612 minutes
            required_rpm = monthly_volume / business_minutes_per_month

            if required_rpm > rate_limit_rpm:
                analysis["feasible"] = False
                analysis["constraints"].append(
                    {
                        "type": "minute_rate_limit",
                        "limit": rate_limit_rpm,
                        "required": required_rpm,
                        "excess": required_rpm - rate_limit_rpm,
                    }
                )

            # Calculate maximum monthly volume given rate limits
            max_monthly_volume = rate_limit_rpm * business_minutes_per_month
            analysis["max_feasible_volume"] = max_monthly_volume

            if monthly_volume > max_monthly_volume * 0.8:  # 80% safety margin
                analysis["recommendations"].append(
                    f"Consider distributing load across {int(monthly_volume / (max_monthly_volume * 0.8)) + 1} accounts"
                )

        return analysis

    def find_break_even_point(
        self,
        cloud_approach: str,
        self_hosted_approach: str,
        max_volume: int = 100000,
        step_size: int = 100,
    ) -> Optional[Dict[str, Any]]:
        """
        Find break-even point between cloud and self-hosted approaches.

        Args:
            cloud_approach: Name of cloud-based approach
            self_hosted_approach: Name of self-hosted approach
            max_volume: Maximum volume to analyze
            step_size: Volume increment for analysis

        Returns:
            Break-even analysis results
        """
        if (
            cloud_approach not in self.cost_models
            or self_hosted_approach not in self.cost_models
        ):
            logger.error("Cost models not found for comparison")
            return None

        # Generate volume range
        volumes = list(range(step_size, max_volume + 1, step_size))

        results = []
        break_even_volume = None
        break_even_found = False

        for volume in volumes:
            cloud_tco = self.calculate_tco(cloud_approach, volume)
            self_hosted_tco = self.calculate_tco(self_hosted_approach, volume)

            if not cloud_tco or not self_hosted_tco:
                continue

            cloud_cost = cloud_tco["total_cost"]
            self_hosted_cost = self_hosted_tco["total_cost"]
            savings = cloud_cost - self_hosted_cost

            results.append(
                {
                    "volume": volume,
                    "cloud_cost": cloud_cost,
                    "self_hosted_cost": self_hosted_cost,
                    "savings": savings,
                    "cloud_cost_per_document": cloud_tco["cost_per_document"],
                    "self_hosted_cost_per_document": self_hosted_tco[
                        "cost_per_document"
                    ],
                }
            )

            # Find break-even point (when self-hosted becomes cheaper)
            if not break_even_found and self_hosted_cost < cloud_cost:
                break_even_volume = volume
                break_even_found = True

        analysis = {
            "cloud_approach": cloud_approach,
            "self_hosted_approach": self_hosted_approach,
            "break_even_volume": break_even_volume,
            "analysis_date": datetime.datetime.now().isoformat(),
            "cost_comparison": results,
            "summary": self._generate_break_even_summary(results, break_even_volume),
        }

        self.analysis_results[f"{cloud_approach}_vs_{self_hosted_approach}"] = analysis
        return analysis

    def _generate_break_even_summary(
        self, results: List[Dict], break_even_volume: Optional[int]
    ) -> Dict[str, Any]:
        """Generate summary for break-even analysis."""
        if not results:
            return {}

        summary = {
            "volumes_analyzed": len(results),
            "min_volume": results[0]["volume"],
            "max_volume": results[-1]["volume"],
            "break_even_volume": break_even_volume,
        }

        if break_even_volume:
            # Find break-even details
            break_even_result = next(
                (r for r in results if r["volume"] == break_even_volume), None
            )
            if break_even_result:
                summary["break_even_cloud_cost"] = break_even_result["cloud_cost"]
                summary["break_even_self_hosted_cost"] = break_even_result[
                    "self_hosted_cost"
                ]
                summary["break_even_savings"] = break_even_result["savings"]

        # Calculate maximum savings
        max_savings_result = max(results, key=lambda x: x["savings"])
        summary["max_savings"] = max_savings_result["savings"]
        summary["max_savings_volume"] = max_savings_result["volume"]

        return summary

    def perform_sensitivity_analysis(
        self,
        approach_name: str,
        base_volume: int,
        parameter_variations: Dict[str, List[float]],
    ) -> Dict[str, Any]:
        """
        Perform sensitivity analysis on cost parameters.

        Args:
            approach_name: Name of the approach to analyze
            base_volume: Base monthly volume for analysis
            parameter_variations: Dict of parameter names and variation values

        Returns:
            Sensitivity analysis results
        """
        if approach_name not in self.cost_models:
            logger.error(f"Cost model not found for {approach_name}")
            return {}

        base_model = self.cost_models[approach_name].copy()
        base_tco = self.calculate_tco(approach_name, base_volume)

        if not base_tco:
            return {}

        base_cost = base_tco["total_cost"]
        sensitivity_results = {
            "approach_name": approach_name,
            "base_volume": base_volume,
            "base_cost": base_cost,
            "parameter_sensitivity": {},
            "analysis_date": datetime.datetime.now().isoformat(),
        }

        for param_name, variations in parameter_variations.items():
            param_results = []

            for variation in variations:
                # Temporarily modify the cost model
                original_value = base_model.get(param_name)
                if original_value is None:
                    continue

                self.cost_models[approach_name][param_name] = variation

                # Calculate TCO with modified parameter
                modified_tco = self.calculate_tco(approach_name, base_volume)
                if modified_tco:
                    cost_change = modified_tco["total_cost"] - base_cost
                    cost_change_percent = (
                        (cost_change / base_cost) * 100 if base_cost > 0 else 0
                    )

                    param_results.append(
                        {
                            "parameter_value": variation,
                            "total_cost": modified_tco["total_cost"],
                            "cost_change": cost_change,
                            "cost_change_percent": cost_change_percent,
                        }
                    )

                # Restore original value
                self.cost_models[approach_name][param_name] = original_value

            sensitivity_results["parameter_sensitivity"][param_name] = param_results

        return sensitivity_results

    def compare_approaches_at_volume(
        self, approach_names: List[str], volume: int
    ) -> Dict[str, Any]:
        """
        Compare multiple approaches at a specific volume.

        Args:
            approach_names: List of approach names to compare
            volume: Monthly volume for comparison

        Returns:
            Comparison results at specified volume
        """
        comparison = {
            "volume": volume,
            "comparison_date": datetime.datetime.now().isoformat(),
            "approaches": {},
            "rankings": {},
        }

        tco_results = {}

        for approach_name in approach_names:
            if approach_name in self.cost_models:
                tco = self.calculate_tco(approach_name, volume)
                if tco:
                    tco_results[approach_name] = tco
                    comparison["approaches"][approach_name] = tco

        if tco_results:
            # Rank by total cost
            cost_ranking = sorted(
                tco_results.keys(), key=lambda k: tco_results[k]["total_cost"]
            )
            comparison["rankings"]["by_total_cost"] = cost_ranking

            # Rank by cost per document
            cost_per_doc_ranking = sorted(
                tco_results.keys(), key=lambda k: tco_results[k]["cost_per_document"]
            )
            comparison["rankings"]["by_cost_per_document"] = cost_per_doc_ranking

            # Calculate savings relative to most expensive
            most_expensive_cost = max(
                tco_results.values(), key=lambda x: x["total_cost"]
            )["total_cost"]

            for approach_name, tco in tco_results.items():
                savings = most_expensive_cost - tco["total_cost"]
                savings_percent = (
                    (savings / most_expensive_cost) * 100
                    if most_expensive_cost > 0
                    else 0
                )

                comparison["approaches"][approach_name][
                    "savings_vs_most_expensive"
                ] = savings
                comparison["approaches"][approach_name][
                    "savings_percent"
                ] = savings_percent

        return comparison

    def generate_cost_report(self, output_path: str):
        """Generate comprehensive cost analysis report."""
        report = {
            "generation_date": datetime.datetime.now().isoformat(),
            "cost_models": self.cost_models,
            "analysis_results": self.analysis_results,
            "summary": {
                "total_approaches": len(self.cost_models),
                "cloud_approaches": len(
                    [m for m in self.cost_models.values() if m["type"] == "cloud_api"]
                ),
                "self_hosted_approaches": len(
                    [m for m in self.cost_models.values() if m["type"] == "self_hosted"]
                ),
                "hybrid_approaches": len(
                    [m for m in self.cost_models.values() if m["type"] == "hybrid"]
                ),
            },
        }

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)

        logger.info(f"Cost analysis report saved to: {output_path}")

    def plot_tco_comparison(
        self,
        approach_names: List[str],
        volume: int,
        time_horizon_months: int = 12,
        save_path: Optional[str] = None,
    ):
        """
        Create bar chart comparing TCO across different approaches.

        Args:
            approach_names: List of approach names to compare
            volume: Monthly volume for comparison
            time_horizon_months: Time horizon for TCO calculation
            save_path: Optional path to save the plot
        """
        tco_data = {}

        for approach_name in approach_names:
            if approach_name in self.cost_models:
                tco = self.calculate_tco(approach_name, volume, time_horizon_months)
                if tco:
                    tco_data[approach_name] = tco

        if not tco_data:
            logger.warning("No valid TCO data found for plotting")
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # Plot 1: Total Cost Comparison
        approaches = list(tco_data.keys())
        total_costs = [tco_data[name]["total_cost"] for name in approaches]
        setup_costs = [tco_data[name].get("setup_cost", 0) for name in approaches]
        operational_costs = [
            tco_data[name]["total_operational_cost"] for name in approaches
        ]

        x_pos = np.arange(len(approaches))

        bars1 = ax1.bar(x_pos, setup_costs, label="Setup Cost", alpha=0.8)
        bars2 = ax1.bar(
            x_pos,
            operational_costs,
            bottom=setup_costs,
            label="Operational Cost",
            alpha=0.8,
        )

        ax1.set_xlabel("OCR Approach")
        ax1.set_ylabel("Total Cost ($)")
        ax1.set_title(
            f"TCO Comparison - {volume:,} docs/month over {time_horizon_months} months"
        )
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(approaches, rotation=45, ha="right")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Add value labels on bars
        for i, total_cost in enumerate(total_costs):
            ax1.text(
                i,
                total_cost + max(total_costs) * 0.01,
                f"${total_cost:,.0f}",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        # Plot 2: Cost per Document
        cost_per_doc = [tco_data[name]["cost_per_document"] for name in approaches]

        bars3 = ax2.bar(x_pos, cost_per_doc, color="lightcoral", alpha=0.8)
        ax2.set_xlabel("OCR Approach")
        ax2.set_ylabel("Cost per Document ($)")
        ax2.set_title("Cost per Document Comparison")
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(approaches, rotation=45, ha="right")
        ax2.grid(True, alpha=0.3)

        # Add value labels
        for i, cost in enumerate(cost_per_doc):
            ax2.text(
                i,
                cost + max(cost_per_doc) * 0.01,
                f"${cost:.4f}",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"TCO comparison plot saved to: {save_path}")
        else:
            plt.show()

        plt.close()

    def plot_break_even_analysis(
        self,
        cloud_approach: str,
        self_hosted_approach: str,
        max_volume: int = 50000,
        step_size: int = 500,
        save_path: Optional[str] = None,
    ):
        """
        Create line plot showing break-even analysis between cloud and self-hosted approaches.

        Args:
            cloud_approach: Name of cloud-based approach
            self_hosted_approach: Name of self-hosted approach
            max_volume: Maximum volume to analyze
            step_size: Volume increment for analysis
            save_path: Optional path to save the plot
        """
        break_even_data = self.find_break_even_point(
            cloud_approach, self_hosted_approach, max_volume, step_size
        )

        if not break_even_data or not break_even_data.get("cost_comparison"):
            logger.warning("No break-even data available for plotting")
            return

        comparison_data = break_even_data["cost_comparison"]
        volumes = [item["volume"] for item in comparison_data]
        cloud_costs = [item["cloud_cost"] for item in comparison_data]
        self_hosted_costs = [item["self_hosted_cost"] for item in comparison_data]

        fig, ax = plt.subplots(figsize=(12, 8))

        # Plot cost curves
        ax.plot(
            volumes,
            cloud_costs,
            label=f"{cloud_approach} (Cloud)",
            linewidth=2,
            marker="o",
            markersize=3,
        )
        ax.plot(
            volumes,
            self_hosted_costs,
            label=f"{self_hosted_approach} (Self-hosted)",
            linewidth=2,
            marker="s",
            markersize=3,
        )

        # Mark break-even point
        break_even_volume = break_even_data.get("break_even_volume")
        if break_even_volume:
            # Find break-even costs
            break_even_item = next(
                (
                    item
                    for item in comparison_data
                    if item["volume"] == break_even_volume
                ),
                None,
            )
            if break_even_item:
                ax.axvline(x=break_even_volume, color="red", linestyle="--", alpha=0.7)
                ax.plot(
                    break_even_volume,
                    break_even_item["cloud_cost"],
                    "ro",
                    markersize=10,
                    label=f"Break-even: {break_even_volume:,} docs/month",
                )

                # Add annotation
                ax.annotate(
                    f'Break-even\n{break_even_volume:,} docs/month\n${break_even_item["cloud_cost"]:,.0f}',
                    xy=(break_even_volume, break_even_item["cloud_cost"]),
                    xytext=(
                        break_even_volume * 1.2,
                        break_even_item["cloud_cost"] * 1.1,
                    ),
                    arrowprops=dict(arrowstyle="->", color="red", alpha=0.7),
                    fontsize=10,
                    ha="center",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
                )

        ax.set_xlabel("Monthly Volume (documents)")
        ax.set_ylabel("Total Cost ($)")
        ax.set_title(f"Break-even Analysis: {cloud_approach} vs {self_hosted_approach}")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Format axes
        ax.ticklabel_format(style="plain", axis="x")
        ax.ticklabel_format(style="plain", axis="y")

        # Add shaded regions
        if break_even_volume:
            ax.axvspan(
                0,
                break_even_volume,
                alpha=0.1,
                color="blue",
                label=f"{cloud_approach} more cost-effective",
            )
            ax.axvspan(
                break_even_volume,
                max_volume,
                alpha=0.1,
                color="green",
                label=f"{self_hosted_approach} more cost-effective",
            )

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Break-even analysis plot saved to: {save_path}")
        else:
            plt.show()

        plt.close()

    def plot_sensitivity_analysis(
        self, sensitivity_results: Dict[str, Any], save_path: Optional[str] = None
    ):
        """
        Create plots showing sensitivity analysis results.

        Args:
            sensitivity_results: Results from perform_sensitivity_analysis method
            save_path: Optional path to save the plot
        """
        if (
            not sensitivity_results
            or "parameter_sensitivity" not in sensitivity_results
        ):
            logger.warning("No sensitivity analysis data available for plotting")
            return

        param_data = sensitivity_results["parameter_sensitivity"]
        base_cost = sensitivity_results["base_cost"]

        # Create subplots for each parameter
        n_params = len(param_data)
        fig, axes = plt.subplots(n_params, 1, figsize=(12, 4 * n_params))

        if n_params == 1:
            axes = [axes]

        for idx, (param_name, param_results) in enumerate(param_data.items()):
            if not param_results:
                continue

            param_values = [item["parameter_value"] for item in param_results]
            total_costs = [item["total_cost"] for item in param_results]
            cost_changes = [item["cost_change_percent"] for item in param_results]

            ax = axes[idx]

            # Create twin axis for percentage change
            ax2 = ax.twinx()

            # Plot absolute costs
            line1 = ax.plot(
                param_values,
                total_costs,
                "b-o",
                linewidth=2,
                markersize=6,
                label="Total Cost",
            )
            ax.axhline(
                y=base_cost,
                color="blue",
                linestyle="--",
                alpha=0.7,
                label=f"Base Cost: ${base_cost:,.0f}",
            )

            # Plot percentage change
            line2 = ax2.plot(
                param_values,
                cost_changes,
                "r-s",
                linewidth=2,
                markersize=6,
                label="Cost Change %",
            )
            ax2.axhline(y=0, color="red", linestyle="--", alpha=0.7)

            ax.set_xlabel(f'{param_name.replace("_", " ").title()}')
            ax.set_ylabel("Total Cost ($)", color="blue")
            ax2.set_ylabel("Cost Change (%)", color="red")
            ax.set_title(
                f'Sensitivity Analysis: {param_name.replace("_", " ").title()}'
            )

            # Combine legends
            lines1, labels1 = ax.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

            ax.grid(True, alpha=0.3)
            ax.tick_params(axis="y", labelcolor="blue")
            ax2.tick_params(axis="y", labelcolor="red")

        plt.suptitle(
            f'Sensitivity Analysis - {sensitivity_results["approach_name"]}',
            fontsize=16,
            fontweight="bold",
        )
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Sensitivity analysis plot saved to: {save_path}")
        else:
            plt.show()

        plt.close()

    def plot_volume_cost_curve(
        self,
        approach_names: List[str],
        volume_range: Tuple[int, int, int],
        time_horizon_months: int = 12,
        save_path: Optional[str] = None,
    ):
        """
        Create line plot showing cost curves across different volumes for multiple approaches.

        Args:
            approach_names: List of approach names to compare
            volume_range: Tuple of (min_volume, max_volume, step_size)
            time_horizon_months: Time horizon for TCO calculation
            save_path: Optional path to save the plot
        """
        min_vol, max_vol, step = volume_range
        volumes = list(range(min_vol, max_vol + 1, step))

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

        colors = plt.cm.get_cmap("tab10")(np.linspace(0, 1, len(approach_names)))

        for i, approach_name in enumerate(approach_names):
            if approach_name not in self.cost_models:
                continue

            total_costs = []
            costs_per_doc = []

            for volume in volumes:
                tco = self.calculate_tco(approach_name, volume, time_horizon_months)
                if tco:
                    total_costs.append(tco["total_cost"])
                    costs_per_doc.append(tco["cost_per_document"])
                else:
                    total_costs.append(0)
                    costs_per_doc.append(0)

            # Plot total costs
            ax1.plot(
                volumes,
                total_costs,
                label=approach_name,
                linewidth=2,
                color=colors[i],
                marker="o",
                markersize=4,
            )

            # Plot cost per document
            ax2.plot(
                volumes,
                costs_per_doc,
                label=approach_name,
                linewidth=2,
                color=colors[i],
                marker="s",
                markersize=4,
            )

        # Format first subplot (Total Cost)
        ax1.set_xlabel("Monthly Volume (documents)")
        ax1.set_ylabel("Total Cost ($)")
        ax1.set_title(f"Total Cost vs Volume ({time_horizon_months} months horizon)")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.ticklabel_format(style="plain", axis="both")

        # Format second subplot (Cost per Document)
        ax2.set_xlabel("Monthly Volume (documents)")
        ax2.set_ylabel("Cost per Document ($)")
        ax2.set_title("Cost per Document vs Volume")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.ticklabel_format(style="plain", axis="x")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Volume cost curve plot saved to: {save_path}")
        else:
            plt.show()

        plt.close()


def create_industry_standard_cost_models(cost_analyzer: CostAnalyzer):
    """
    Add industry-standard cost models to the analyzer.

    Args:
        cost_analyzer: CostAnalyzer instance to populate
    """
    # Google Document AI - Custom extractor 1 pricing
    cost_analyzer.add_cloud_api_cost_model(
        "Google Document AI",
        cost_per_page=0.03,  # $30 per 1,000 pages = $0.03 per page (1-1,000,000 pages/month)
        volume_tiers={
            1000000: 0.02
        },  # $20 per 1,000 pages = $0.02 per page (1,000,001+ pages/month)
        setup_fee=0.0,
        monthly_fee=0.0,
        rate_limit_rpm=1800,  # 1,800 requests per minute
        rate_limit_daily=100000,  # 100,000 requests per day
    )

    # Amazon Textract
    cost_analyzer.add_cloud_api_cost_model(
        "Amazon Textract",
        cost_per_page=0.050,  # $0.050 per page for AnalyzeExpense
        volume_tiers={1000: 0.045, 10000: 0.040},
        setup_fee=0.0,
        monthly_fee=0.0,
        rate_limit_rpm=120,  # 2 transactions per second = 120 per minute
        rate_limit_daily=None,  # No explicit daily limit documented
    )

    # Microsoft Form Recognizer
    cost_analyzer.add_cloud_api_cost_model(
        "Microsoft Form Recognizer",
        cost_per_page=0.020,  # $0.020 per page
        volume_tiers={5000: 0.015, 20000: 0.012},
        setup_fee=0.0,
        monthly_fee=0.0,
        rate_limit_rpm=900,  # 15 transactions per second = 900 per minute
        rate_limit_daily=None,  # No explicit daily limit documented
    )

    # PaddleOCR (Self-hosted on cloud)
    cost_analyzer.add_self_hosted_cost_model(
        "PaddleOCR",
        setup_cost=500,  # Server setup and configuration
        monthly_operational_cost=150,  # GPU instance (e.g., AWS p3.xlarge)
        developer_hours=40,  # Initial setup and integration
        hourly_rate=60,
        hardware_depreciation_months=36,
        maintenance_hours_per_month=4,
    )

    # Tesseract (Self-hosted)
    cost_analyzer.add_self_hosted_cost_model(
        "Tesseract",
        setup_cost=200,  # Minimal setup cost
        monthly_operational_cost=80,  # CPU instance
        developer_hours=20,  # Simpler setup
        hourly_rate=60,
        hardware_depreciation_months=36,
        maintenance_hours_per_month=2,
    )

    # Donut (Self-hosted, GPU required)
    cost_analyzer.add_self_hosted_cost_model(
        "Donut",
        setup_cost=1000,  # Higher GPU requirements and setup complexity
        monthly_operational_cost=300,  # High-end GPU instance
        developer_hours=80,  # Complex setup and fine-tuning
        hourly_rate=60,
        hardware_depreciation_months=24,  # Faster depreciation for GPUs
        maintenance_hours_per_month=6,
    )


if __name__ == "__main__":
    # Test the cost analyzer
    cost_analyzer = CostAnalyzer()

    # Add industry standard cost models
    create_industry_standard_cost_models(cost_analyzer)

    # Test TCO calculation
    volume = 5000
    google_tco = cost_analyzer.calculate_tco("Google Document AI", volume, 12)
    paddle_tco = cost_analyzer.calculate_tco("PaddleOCR", volume, 12)

    print(f"TCO Comparison at {volume} documents/month:")
    print(
        f"Google Document AI: ${google_tco['total_cost']:.2f} (${google_tco['cost_per_document']:.4f} per doc)"
    )
    print(
        f"PaddleOCR: ${paddle_tco['total_cost']:.2f} (${paddle_tco['cost_per_document']:.4f} per doc)"
    )

    # Test break-even analysis
    break_even = cost_analyzer.find_break_even_point("Google Document AI", "PaddleOCR")
    if break_even and break_even["break_even_volume"]:
        print(f"Break-even point: {break_even['break_even_volume']:,} documents/month")
    else:
        print("No break-even point found within analysis range")

    # Test rate limit feasibility
    print(f"\nRate Limit Feasibility Analysis:")
    high_volume = 50000
    feasibility = cost_analyzer.check_rate_limit_feasibility(
        "Google Document AI", high_volume
    )
    print(
        f"Google Document AI at {high_volume:,} docs/month: {'✓ Feasible' if feasibility['feasible'] else '✗ Not feasible'}"
    )
    if feasibility.get("max_feasible_volume"):
        print(
            f"Maximum feasible volume: {feasibility['max_feasible_volume']:,.0f} documents/month"
        )
    for constraint in feasibility.get("constraints", []):
        print(
            f"  - {constraint['type']}: requires {constraint['required']:.1f}, limit is {constraint['limit']}"
        )
