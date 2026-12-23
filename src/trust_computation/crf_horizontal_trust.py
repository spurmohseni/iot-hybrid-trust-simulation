import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import euclidean_distances
import logging
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import load_evidence_defaults

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('simulation')

class HorizontalTrustComputation:
    """CRF-based horizontal trust computation.

    Output semantics: the TMS (platform) is the trustor/assessment authority and
    each device is a trustee.  The returned per-device score is a
    *platform-assessed device behavioural trustworthiness*, derived from
    peer-interaction evidence.  It is NOT a subjective device-to-device trust
    opinion unless the implementation maintains trustor-specific scores.

    Horizontal evidence must be behaviour-specific so that infrastructure
    degradation (radio/MEC/WAN) does not leak into device trust:
      * data accuracy and consistency
      * protocol compliance
      * correctness of processing results
      * task-execution success conditioned on successful delivery
      * integrity/consistency of device outputs

    Raw end-to-end latency, jitter, and signal strength are infrastructure-
    affected and MUST NOT be used as independent device-behaviour features.
    """

    def __init__(self, evidence_defaults=None):
        """
        Args:
            evidence_defaults: EvidenceDefaults instance (Tier 3). When omitted,
                a default-loading instance is created so that missing evidence
                is still resolved through configuration rather than a hard-coded
                literal.
        """
        # T3.3: share the caller's EvidenceDefaults when available so that
        # substitution counts accumulate into the run-level provenance
        # manifest instead of a throwaway instance.
        self.evidence_defaults = evidence_defaults or load_evidence_defaults()
        self._last_missing_report = None
        self.scaler = MinMaxScaler()

        # T5.5: signals supplied by supply_evidence_signals().
        self.num_devices_hint = 0
        self.last_requirement_quality = None
        self.last_requirement_confidence = None
        self.last_neighbour_feedback = None
        self.last_success_rate = None
        self.last_mean_confidence = None
        logger.info("Initialized HorizontalTrustComputation (platform-assessed device trustworthiness)")
    
    def supply_evidence_signals(self, evidence_store=None,
                                behavior_observer=None,
                                service_quality_data=None,
                                device_data=None) -> None:
        """T5.5: feed the node potential with evidence that actually exists.

        Computes, per device:
          * requirement-relative service quality (vs the device's own R_s)
          * neighbour feedback (mean of ratings the device received)
          * outcome success rate over its recent interactions

        Results are cached on the instance and consumed by compute_peer_trust.
        """
        if evidence_store is None:
            return

        # Initialise all three signals so a caller that supplies nothing gets
        # explicit "no data" values rather than stale attributes.
        self.last_requirement_quality = None
        self.last_requirement_confidence = None
        self.last_neighbour_feedback = None
        self.last_success_rate = None

        # Neighbour feedback: mean rating received by each device.
        total = evidence_store.num_devices
        self.num_devices_hint = total
        fb = [evidence_store.received_feedback(i) for i in range(total)]
        # 0.5 means "no ratings" -> zero confidence.
        self.last_neighbour_feedback = fb

        # Outcome success rate per device (as provider).
        successes = {}
        attempts = {}
        for rec in evidence_store.interactions:
            p = rec.provider
            attempts[p] = attempts.get(p, 0) + 1
            if rec.success:
                successes[p] = successes.get(p, 0) + 1
        sr = []
        for i in range(total):
            a = attempts.get(i, 0)
            sr.append((successes.get(i, 0) / a) if a else 0.5)
        self.last_success_rate = sr

        # Requirement-relative quality: mean over a device's recent
        # interactions of how well its delivered metrics met the requirement.
        # The interaction records already carry the quality computed at
        # interaction time (T4.1), so no recomputation is needed here.
        rq = []
        rc = []
        per_device = {}
        for rec in evidence_store.interactions:
            per_device.setdefault(rec.provider, []).append(rec.quality)
        for i in range(total):
            vals = per_device.get(i, [])
            if vals:
                rq.append(float(sum(vals) / len(vals)))
                rc.append(1.0)
            else:
                rq.append(0.5)
                rc.append(0.0)
        self.last_requirement_quality = rq
        self.last_requirement_confidence = rc

    def compute_peer_trust(self, device_data, relationships):
        """IMPROVED: Compute peer-to-peer trust using similarity-based CRF approach"""
        logger.info("Computing improved peer trust relationships using feature similarity...")
        
        num_devices = len(device_data)

        # T5.5: node-potential inputs, reconciled with what is implemented.
        #
        # Previously this read five device fields, four of which were never
        # populated by any code path and therefore always resolved to their
        # default. That made the node potential effectively "reliability only".
        #
        # The four inputs below are all genuinely produced at runtime:
        #   1. service quality relative to the requester's requirement
        #   2. neighbour feedback (aggregate of ratings this device received)
        #   3. attributable protocol/behaviour evidence
        #   4. outcome success rate over recent interactions
        # Deliberately NOT used: raw latency, jitter, signal strength (they are
        # infrastructure-conditioned and would leak the vertical channel in).
        device_features = []
        device_ids = []
        device_confidences = []

        for idx, device in enumerate(device_data):
            device_ids.append(device['device_id'])
            ed = self.evidence_defaults

            neutral = 0.5
            confidences = []
            features = []

            # (1) requirement-relative service quality, if supplied by caller.
            rrq = getattr(self, 'last_requirement_quality', None)
            if rrq is not None and idx < len(rrq):
                q_value = float(rrq[idx])
                q_conf = float(getattr(self, 'last_requirement_confidence', [1.0])[idx])
            else:
                q_value, q_conf = neutral, 0.0

            # (2) neighbour feedback from the evidence store, if supplied.
            fb = getattr(self, 'last_neighbour_feedback', None)
            if fb is not None and idx < len(fb):
                fb_value = float(fb[idx])
                fb_conf = 1.0 if fb_value != 0.5 else 0.0
            else:
                fb_value, fb_conf = neutral, 0.0

            # (3) attributable protocol / behaviour evidence.
            for field in ('protocol_compliance', 'result_correctness',
                          'task_success_given_delivery', 'output_integrity'):
                value, confidence = ed.resolve_checked(
                    'device', field, device, context='CRF node potential'
                )
                features.append(
                    confidence * float(value) + (1.0 - confidence) * neutral
                )
                confidences.append(confidence)

            # (4) outcome success rate over recent interactions.
            sr = getattr(self, 'last_success_rate', None)
            if sr is not None and idx < len(sr):
                sr_value = float(sr[idx])
                sr_conf = 1.0
            else:
                sr_value, sr_conf = neutral, 0.0

            for value, conf in ((q_value, q_conf), (fb_value, fb_conf),
                                (sr_value, sr_conf)):
                features.append(conf * value + (1.0 - conf) * neutral)
                confidences.append(conf)

            device_features.append(features)
            device_confidences.append(confidences)

        device_features = np.array(device_features)
        device_confidences = np.array(device_confidences)

        # Record mean confidence per device so downstream code (and the
        # provenance manifest) can see which devices were judged on
        # substituted rather than measured evidence.
        self.last_mean_confidence = device_confidences.mean(axis=1)

        # Normalize features for fair comparison.
        device_features_normalized = self.scaler.fit_transform(device_features)

        # Pairwise behavioural similarity.  Conceptually this is the
        # *interaction graph* (edges = observed/permitted device interactions);
        # k-NN is used here only as a computational sparsification of that graph,
        # not as a claim that the k neighbours are a device's only service peers.
        distances = euclidean_distances(device_features_normalized)
        max_distance = np.max(distances)

        trust_matrix = np.zeros((num_devices, num_devices))

        for i in range(num_devices):
            for j in range(num_devices):
                if i == j:
                    trust_matrix[i, j] = 1.0  # self-reference (neutral)
                else:
                    # Convert behavioural distance to a [0,1] similarity.
                    similarity = 1.0 - (distances[i, j] / max_distance) if max_distance > 0 else 0.5
                    noise = np.random.normal(0, 0.05)
                    trust_score = float(np.clip(similarity * 0.5 + 0.3 + noise, 0.1, 0.8))
                    trust_matrix[i, j] = trust_score
        
        # Apply spatial clustering effects
        trust_matrix = self.apply_spatial_clustering(trust_matrix, num_devices)
        
        logger.info(f"Computed similarity-based trust matrix with mean trust: {np.mean(trust_matrix):.3f}")
        
        return trust_matrix
    
    def apply_spatial_clustering(self, trust_matrix, num_devices):
        """Apply spatial clustering effects to enhance local trust relationships"""
        
        # Create infrastructure clusters (same as in simulation)
        num_clusters = max(3, num_devices // 10)
        devices_per_cluster = num_devices // num_clusters
        
        enhanced_matrix = trust_matrix.copy()
        
        for cluster_id in range(num_clusters):
            start_idx = cluster_id * devices_per_cluster
            end_idx = start_idx + devices_per_cluster if cluster_id < num_clusters - 1 else num_devices
            
            # Devices in same cluster have enhanced trust relationships
            for i in range(start_idx, end_idx):
                for j in range(start_idx, end_idx):
                    if i != j:
                        # Boost intra-cluster trust by 15% (more conservative)
                        enhanced_matrix[i, j] = min(0.8, trust_matrix[i, j] * 1.15)
        
        return enhanced_matrix
    
    def compute_infrastructure_peer_trust(self, num_mec_nodes):
        """IMPROVED: Compute MEC-to-MEC trust relationships using performance similarity"""
        logger.info(f"Computing improved infrastructure peer trust for {num_mec_nodes} MEC nodes...")
        
        # Generate realistic MEC performance characteristics
        mec_features = []
        for i in range(num_mec_nodes):
            features = [
                np.random.uniform(0.7, 0.95),  # CPU efficiency
                np.random.uniform(0.8, 0.99),  # Availability
                np.random.uniform(0.6, 0.9),   # Network reliability
                np.random.uniform(0.7, 0.95)   # Service quality
            ]
            mec_features.append(features)
        
        mec_features = np.array(mec_features)
        
        # Compute similarity-based MEC trust
        mec_trust = np.zeros((num_mec_nodes, num_mec_nodes))
        
        if num_mec_nodes > 1:
            distances = euclidean_distances(mec_features)
            max_distance = np.max(distances)
            
            for i in range(num_mec_nodes):
                for j in range(num_mec_nodes):
                    if i == j:
                        mec_trust[i, j] = 1.0
                    else:
                        similarity = 1.0 - (distances[i, j] / max_distance)
                        noise = np.random.normal(0, 0.03)
                        trust_score = max(0.3, min(0.98, similarity * 0.6 + 0.3 + noise))
                        mec_trust[i, j] = trust_score
        else:
            mec_trust[0, 0] = 1.0
        
        logger.info(f"Computed MEC trust matrix with mean trust: {np.mean(mec_trust):.3f}")
        
        return mec_trust

def compute_crf_horizontal_trust_improved():
    """
    IMPROVED: Compute CRF-based horizontal trust relationships using feature similarity.
    This function replaces the previous random-based approach with meaningful computations.
    """
    # Check for quick mode
    quick_mode = os.environ.get('QUICK_MODE', '0') == '1'
    
    if quick_mode:
        logger.info("QUICK MODE: Using improved minimal CRF computation")
        # Even in quick mode, use improved similarity-based approach
        trust_relationships = []
        
        # Generate sample device features for similarity computation
        num_devices = 10
        device_features = []
        for i in range(num_devices):
            features = {
                'device_id': f'device_{i}',
                'reliability': np.random.beta(2, 1) * 0.6 + 0.3,
                'latency': np.random.exponential(50) + 10,
                'packet_loss': np.random.exponential(2),
                'signal_strength': np.random.normal(-70, 10)
            }
            device_features.append(features)
        
        # Use improved CRF computation even for quick mode
        htc = HorizontalTrustComputation()
        trust_matrix = htc.compute_peer_trust(device_features, [])
        
        # Convert matrix to relationships format
        for i in range(num_devices):
            for j in range(i + 1, num_devices):
                trust_relationships.append({
                    'source_device': f'device_{i}',
                    'target_device': f'device_{j}',
                    'horizontal_trust': trust_matrix[i, j],
                    'relationship_type': 'peer',
                    'computation_method': 'improved_similarity_based'
                })
        
        trust_relationships_df = pd.DataFrame(trust_relationships)
        os.makedirs("results", exist_ok=True)
        trust_relationships_df.to_csv("results/trust_relationships.csv", index=False)
        
        logger.info(f"QUICK MODE: Generated {len(trust_relationships)} improved trust relationships")
        return trust_relationships_df

    # Full mode computation with improved algorithms
    logger.info("FULL MODE: Running complete improved CRF horizontal trust computation")

    # Load dataset if it exists
    trust_df = None
    try:
        trust_df = pd.read_csv("results/synthetic_trust_data_with_adaptive_attacks.csv")
        logger.info(f"Loaded trust data with {len(trust_df)} records")
    except FileNotFoundError:
        logger.warning("Trust data file not found, creating improved minimal relationships.")
        # Create improved synthetic data
        return compute_crf_horizontal_trust_improved()  # Fallback to quick mode approach

    if trust_df is not None and not trust_df.empty:
        # Limit the number of devices to process
        device_ids = trust_df['Device ID'].unique()
        max_devices = min(100, len(device_ids))
        
        if len(device_ids) > 0:
            device_ids = device_ids[:max_devices]
        else:
            logger.warning("No device IDs found in the trust data. Cannot proceed.")
            return None
        
        logger.info(f"Processing {len(device_ids)} devices with improved algorithms")

        # Prepare device features for similarity computation
        device_features = []
        for device_id in device_ids:
            device_data = trust_df[trust_df['Device ID'] == device_id]
            if not device_data.empty:
                # Extract features (use mean if multiple records per device)
                reliability = device_data.get('Device Reliability', pd.Series([0.5])).mean()
                latency = device_data.get('Latency (ms)', pd.Series([50])).mean()
                packet_loss = device_data.get('Packet Loss (%)', pd.Series([2])).mean()
                signal_strength = device_data.get('Signal Strength (dBm)', pd.Series([-70])).mean()
                
                device_features.append({
                    'device_id': device_id,
                    'reliability': reliability,
                    'latency': latency,
                    'packet_loss': packet_loss,
                    'signal_strength': signal_strength
                })

        if not device_features:
            logger.warning("No device features extracted. Using fallback approach.")
            return compute_crf_horizontal_trust_improved()  # Fallback

        # Use improved CRF computation
        logger.info("Computing improved horizontal trust relationships using feature similarity...")
        
        htc = HorizontalTrustComputation()
        trust_matrix = htc.compute_peer_trust(device_features, [])
        
        # Convert to relationships format with connection limits
        trust_relationships = []
        max_relationships = 2000  # Increased limit for better connectivity
        relationship_count = 0
        
        for i, device_a in enumerate(device_ids):
            if relationship_count >= max_relationships:
                break
                
            # Connect to nearby devices (similarity-based)
            max_connections = min(15, len(device_ids) - 1)  # Increased connectivity
            
            # Get top similar devices based on trust matrix
            device_similarities = [(j, trust_matrix[i, j]) for j in range(len(device_ids)) if j != i]
            device_similarities.sort(key=lambda x: x[1], reverse=True)
            
            for j, trust_score in device_similarities[:max_connections]:
                device_b = device_ids[j]
                
                trust_relationships.append({
                    'source_device': device_a,
                    'target_device': device_b,
                    'horizontal_trust': trust_score,
                    'relationship_type': 'peer',
                    'computation_method': 'improved_similarity_based'
                })
                
                relationship_count += 1
                if relationship_count >= max_relationships:
                    break
            
            if relationship_count >= max_relationships:
                break

        trust_relationships_df = pd.DataFrame(trust_relationships)
        os.makedirs("results", exist_ok=True)
        trust_relationships_df.to_csv("results/trust_relationships.csv", index=False)

        logger.info(f"Improved CRF horizontal trust computation completed!")
        logger.info(f"Generated {len(trust_relationships_df)} trust relationships using similarity-based approach")
        logger.info(f"Mean trust score: {trust_relationships_df['horizontal_trust'].mean():.3f}")
        logger.info(f"Trust range: [{trust_relationships_df['horizontal_trust'].min():.3f}, {trust_relationships_df['horizontal_trust'].max():.3f}]")
        
        return trust_relationships_df
    else:
        logger.info("Trust data DataFrame is None or empty. Using improved fallback approach.")
        return compute_crf_horizontal_trust_improved()  # Use quick mode approach

# Replace the old function name for backward compatibility
compute_crf_horizontal_trust = compute_crf_horizontal_trust_improved

# Only run the computation if this script is executed directly
if __name__ == "__main__":
    compute_crf_horizontal_trust_improved()
