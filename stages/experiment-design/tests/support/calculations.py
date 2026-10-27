from logos_experiment_design.science.models import CalculationRequest, ClusterInputs, Quantity


def q(value, unit="points", provenance="assumption"):
    return Quantity(value=value, unit=unit, provenance=provenance)


def request(cluster=False):
    return CalculationRequest(
        calculator_id="cluster_equal_size_t" if cluster else "independent_pooled_t",
        model="Pooled t test of cluster means" if cluster else "Pooled two-sample t test",
        contrast_type="non_inferiority",
        direction="increase",
        outcome_kind="continuous",
        outcome_unit="points",
        alpha=0.025,
        sidedness="one_sided",
        margin=q(3),
        effect=q(0),
        sd=q(10),
        n_per_arm=None if cluster else 51,
        target_power=0.8,
        common_variance=True,
        unit_of_randomization="class" if cluster else "participant",
        unit_of_analysis="class" if cluster else "participant",
        cluster=ClusterInputs(
            unit="class",
            size=q(25, "students"),
            icc=q(0.1, ""),
            clusters_per_arm=20,
            equal_size=True,
            independent_clusters=True,
        )
        if cluster
        else None,
    )
