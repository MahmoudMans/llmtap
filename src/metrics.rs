use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::proxy::CompletedTrace;
use crate::sse::compute_percentile;
use crate::storage::StoredTrace;

/// Default maximum number of rolling samples retained per metric sparkline ring buffer.
pub const DEFAULT_METRICS_CAPACITY: usize = 64;

/// Upper bound on distinct model buckets tracked in memory so adversarial random model names
/// cannot grow memory without bound.
const MAX_TRACKED_MODELS: usize = 256;

/// Overflow bucket name used only when more than [`MAX_TRACKED_MODELS`] distinct models are seen.
const OVERFLOW_MODEL_BUCKET: &str = "(other)";

/// Conservative baseline throughput (tokens/sec) used to estimate saved inference time on a cache
/// hit only when no non-cache inference latency has been observed yet for any model.
const FALLBACK_ESTIMATED_TOK_PER_SEC: f64 = 30.0;

/// Bounded ring buffer storing the most recent finite non-negative `f64` samples.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricRingBuffer {
    capacity: usize,
    samples: VecDeque<f64>,
}

impl MetricRingBuffer {
    /// Creates a bounded ring buffer retaining at most `capacity.max(1)` samples.
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            samples: VecDeque::with_capacity(cap),
        }
    }

    /// Appends a sample if it is finite and non-negative, evicting the oldest sample when full.
    pub fn push(&mut self, value: f64) {
        if !value.is_finite() || value < 0.0 {
            return;
        }
        if self.samples.len() >= self.capacity {
            self.samples.pop_front();
        }
        self.samples.push_back(value);
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn samples(&self) -> &VecDeque<f64> {
        &self.samples
    }

    pub fn latest(&self) -> Option<f64> {
        self.samples.back().copied()
    }

    pub fn avg(&self) -> Option<f64> {
        if self.samples.is_empty() {
            return None;
        }
        let sum: f64 = self.samples.iter().copied().sum();
        Some(sum / self.samples.len() as f64)
    }

    /// Computes percentile `p` in `0.0..=1.0` (e.g. `0.50` for median, `0.95` for p95).
    pub fn percentile(&self, p: f64) -> Option<f64> {
        if self.samples.is_empty() {
            return None;
        }
        let values: Vec<f64> = self.samples.iter().copied().collect();
        compute_percentile(&values, p)
    }

    /// Converts rolling samples into rounded `u64` points suitable for `ratatui::widgets::Sparkline`.
    pub fn as_sparkline_u64(&self) -> Vec<u64> {
        self.samples
            .iter()
            .map(|&v| {
                let rounded = v.round();
                if !rounded.is_finite() || rounded <= 0.0 {
                    0
                } else if rounded >= u64::MAX as f64 {
                    u64::MAX
                } else {
                    rounded as u64
                }
            })
            .collect()
    }
}

/// Lightweight view of trace fields needed to update rolling metrics.
#[derive(Debug, Clone, Copy)]
pub struct TraceMetricSample<'a> {
    pub model: &'a str,
    pub cache_hit: bool,
    pub status_code: u16,
    pub has_error: bool,
    pub ttft_ms: Option<f64>,
    pub total_ms: f64,
    pub tok_per_sec: Option<f64>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
}

impl<'a> From<&'a CompletedTrace> for TraceMetricSample<'a> {
    fn from(trace: &'a CompletedTrace) -> Self {
        Self {
            model: &trace.model,
            cache_hit: trace.cache_hit,
            status_code: trace.status_code,
            has_error: trace.status_code >= 400 || trace.error_msg.is_some(),
            ttft_ms: trace.ttft_ms,
            total_ms: trace.total_ms,
            tok_per_sec: trace.tok_per_sec,
            prompt_tokens: trace.prompt_tokens,
            completion_tokens: trace.completion_tokens,
        }
    }
}

impl<'a> From<&'a StoredTrace> for TraceMetricSample<'a> {
    fn from(trace: &'a StoredTrace) -> Self {
        Self {
            model: &trace.model,
            cache_hit: trace.cache_hit,
            status_code: trace.status_code,
            has_error: trace.status_code >= 400 || trace.error_msg.is_some(),
            ttft_ms: trace.ttft_ms,
            total_ms: trace.total_ms,
            tok_per_sec: trace.tok_per_sec,
            prompt_tokens: trace.prompt_tokens,
            completion_tokens: trace.completion_tokens,
        }
    }
}

/// Rolling telemetry and counters tracked for a single resolved model.
#[derive(Debug, Clone)]
pub struct ModelMetrics {
    model: String,
    total_requests: u64,
    cache_hits: u64,
    error_requests: u64,
    inference_count: u64,
    inference_total_ms_sum: f64,
    cache_hit_total_ms_sum: f64,
    cache_hit_completion_tokens_sum: u64,
    ttft_ms: MetricRingBuffer,
    tok_per_sec: MetricRingBuffer,
    ttft_ms_sum: f64,
    ttft_ms_count: u64,
    tok_per_sec_sum: f64,
    tok_per_sec_count: u64,
    total_prompt_tokens: u64,
    total_completion_tokens: u64,
}

impl ModelMetrics {
    fn new(model: String, capacity: usize) -> Self {
        Self {
            model,
            total_requests: 0,
            cache_hits: 0,
            error_requests: 0,
            inference_count: 0,
            inference_total_ms_sum: 0.0,
            cache_hit_total_ms_sum: 0.0,
            cache_hit_completion_tokens_sum: 0,
            ttft_ms: MetricRingBuffer::new(capacity),
            tok_per_sec: MetricRingBuffer::new(capacity),
            ttft_ms_sum: 0.0,
            ttft_ms_count: 0,
            tok_per_sec_sum: 0.0,
            tok_per_sec_count: 0,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
        }
    }

    fn record(&mut self, sample: TraceMetricSample<'_>) {
        self.total_requests = self.total_requests.saturating_add(1);
        self.total_prompt_tokens = self
            .total_prompt_tokens
            .saturating_add(sample.prompt_tokens);
        self.total_completion_tokens = self
            .total_completion_tokens
            .saturating_add(sample.completion_tokens);

        if sample.has_error {
            self.error_requests = self.error_requests.saturating_add(1);
            return;
        }

        if sample.cache_hit {
            self.cache_hits = self.cache_hits.saturating_add(1);
            if sample.total_ms.is_finite() && sample.total_ms >= 0.0 {
                self.cache_hit_total_ms_sum += sample.total_ms;
            }
            self.cache_hit_completion_tokens_sum = self
                .cache_hit_completion_tokens_sum
                .saturating_add(sample.completion_tokens);
            return;
        }

        if sample.total_ms.is_finite() && sample.total_ms >= 0.0 {
            self.inference_count = self.inference_count.saturating_add(1);
            self.inference_total_ms_sum += sample.total_ms;
        }

        if let Some(ttft) = sample.ttft_ms {
            if ttft.is_finite() && ttft >= 0.0 {
                self.ttft_ms.push(ttft);
                self.ttft_ms_sum += ttft;
                self.ttft_ms_count = self.ttft_ms_count.saturating_add(1);
            }
        }

        if let Some(tps) = sample.tok_per_sec {
            if tps.is_finite() && tps > 0.0 {
                self.tok_per_sec.push(tps);
                self.tok_per_sec_sum += tps;
                self.tok_per_sec_count = self.tok_per_sec_count.saturating_add(1);
            }
        }
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn total_requests(&self) -> u64 {
        self.total_requests
    }

    pub fn cache_hits(&self) -> u64 {
        self.cache_hits
    }

    pub fn error_requests(&self) -> u64 {
        self.error_requests
    }

    pub fn total_prompt_tokens(&self) -> u64 {
        self.total_prompt_tokens
    }

    pub fn total_completion_tokens(&self) -> u64 {
        self.total_completion_tokens
    }

    /// Fraction of requests served from cache in `0.0..=1.0`.
    pub fn cache_hit_rate(&self) -> f64 {
        if self.total_requests == 0 {
            0.0
        } else {
            self.cache_hits as f64 / self.total_requests as f64
        }
    }

    pub fn ttft_ring(&self) -> &MetricRingBuffer {
        &self.ttft_ms
    }

    pub fn tok_per_sec_ring(&self) -> &MetricRingBuffer {
        &self.tok_per_sec
    }

    pub fn avg_ttft_ms(&self) -> Option<f64> {
        if self.ttft_ms_count == 0 {
            None
        } else {
            Some(self.ttft_ms_sum / self.ttft_ms_count as f64)
        }
    }

    pub fn rolling_avg_ttft_ms(&self) -> Option<f64> {
        self.ttft_ms.avg()
    }

    pub fn latest_ttft_ms(&self) -> Option<f64> {
        self.ttft_ms.latest()
    }

    pub fn p50_ttft_ms(&self) -> Option<f64> {
        self.ttft_ms.percentile(0.50)
    }

    pub fn p95_ttft_ms(&self) -> Option<f64> {
        self.ttft_ms.percentile(0.95)
    }

    pub fn avg_tok_per_sec(&self) -> Option<f64> {
        if self.tok_per_sec_count == 0 {
            None
        } else {
            Some(self.tok_per_sec_sum / self.tok_per_sec_count as f64)
        }
    }

    pub fn rolling_avg_tok_per_sec(&self) -> Option<f64> {
        self.tok_per_sec.avg()
    }

    pub fn latest_tok_per_sec(&self) -> Option<f64> {
        self.tok_per_sec.latest()
    }

    pub fn avg_inference_ms(&self) -> Option<f64> {
        if self.inference_count == 0 {
            None
        } else {
            Some(self.inference_total_ms_sum / self.inference_count as f64)
        }
    }

    pub fn ttft_sparkline(&self) -> Vec<u64> {
        self.ttft_ms.as_sparkline_u64()
    }

    pub fn tok_per_sec_sparkline(&self) -> Vec<u64> {
        self.tok_per_sec.as_sparkline_u64()
    }

    /// Estimates inference seconds saved by cache hits for this model.
    ///
    /// Uses this model's observed average non-cache inference latency first, falling back to the
    /// global average non-cache inference latency, and finally to a conservative token-rate
    /// estimate if only cache hits have been seen so far.
    pub fn estimated_saved_secs(&self, global_avg_inference_ms: Option<f64>) -> f64 {
        if self.cache_hits == 0 {
            return 0.0;
        }
        let baseline_ms_total = if let Some(model_avg_ms) = self.avg_inference_ms() {
            model_avg_ms * self.cache_hits as f64
        } else if let Some(global_avg_ms) = global_avg_inference_ms {
            global_avg_ms * self.cache_hits as f64
        } else if self.cache_hit_completion_tokens_sum > 0 {
            (self.cache_hit_completion_tokens_sum as f64 / FALLBACK_ESTIMATED_TOK_PER_SEC) * 1000.0
        } else {
            0.0
        };
        let saved_ms = (baseline_ms_total - self.cache_hit_total_ms_sum).max(0.0);
        if saved_ms.is_finite() {
            saved_ms / 1000.0
        } else {
            0.0
        }
    }

    fn snapshot(&self, global_avg_inference_ms: Option<f64>) -> ModelMetricsSnapshot {
        ModelMetricsSnapshot {
            model: self.model.clone(),
            total_requests: self.total_requests,
            cache_hits: self.cache_hits,
            error_requests: self.error_requests,
            cache_hit_rate: self.cache_hit_rate(),
            avg_ttft_ms: self.avg_ttft_ms(),
            latest_ttft_ms: self.latest_ttft_ms(),
            p50_ttft_ms: self.p50_ttft_ms(),
            p95_ttft_ms: self.p95_ttft_ms(),
            avg_tok_per_sec: self.avg_tok_per_sec(),
            latest_tok_per_sec: self.latest_tok_per_sec(),
            estimated_saved_secs: self.estimated_saved_secs(global_avg_inference_ms),
            ttft_sparkline: self.ttft_sparkline(),
            tok_per_sec_sparkline: self.tok_per_sec_sparkline(),
        }
    }
}

/// Immutable per-model metrics view rendered in the TUI Metrics tab.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelMetricsSnapshot {
    pub model: String,
    pub total_requests: u64,
    pub cache_hits: u64,
    pub error_requests: u64,
    pub cache_hit_rate: f64,
    pub avg_ttft_ms: Option<f64>,
    pub latest_ttft_ms: Option<f64>,
    pub p50_ttft_ms: Option<f64>,
    pub p95_ttft_ms: Option<f64>,
    pub avg_tok_per_sec: Option<f64>,
    pub latest_tok_per_sec: Option<f64>,
    pub estimated_saved_secs: f64,
    pub ttft_sparkline: Vec<u64>,
    pub tok_per_sec_sparkline: Vec<u64>,
}

/// Immutable global + per-model telemetry snapshot rendered by the TUI header and Metrics tab.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricsSnapshot {
    pub total_requests: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub error_requests: u64,
    pub cache_hit_rate: f64,
    pub avg_ttft_ms: Option<f64>,
    pub avg_tok_per_sec: Option<f64>,
    pub estimated_saved_secs: f64,
    pub models: Vec<ModelMetricsSnapshot>,
}

/// Aggregates global KPIs and bounded per-model rolling sparkline buffers across traces.
#[derive(Debug, Clone)]
pub struct MetricsTracker {
    capacity: usize,
    total_requests: u64,
    cache_hits: u64,
    error_requests: u64,
    inference_count: u64,
    inference_total_ms_sum: f64,
    global_ttft_ms_sum: f64,
    global_ttft_ms_count: u64,
    global_tok_per_sec_sum: f64,
    global_tok_per_sec_count: u64,
    global_ttft_ring: MetricRingBuffer,
    global_tok_per_sec_ring: MetricRingBuffer,
    models: BTreeMap<String, ModelMetrics>,
}

impl Default for MetricsTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl MetricsTracker {
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_METRICS_CAPACITY)
    }

    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            total_requests: 0,
            cache_hits: 0,
            error_requests: 0,
            inference_count: 0,
            inference_total_ms_sum: 0.0,
            global_ttft_ms_sum: 0.0,
            global_ttft_ms_count: 0,
            global_tok_per_sec_sum: 0.0,
            global_tok_per_sec_count: 0,
            global_ttft_ring: MetricRingBuffer::new(cap),
            global_tok_per_sec_ring: MetricRingBuffer::new(cap),
            models: BTreeMap::new(),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn record_completed_trace(&mut self, trace: &CompletedTrace) {
        self.record_sample(TraceMetricSample::from(trace));
    }

    pub fn record_stored_trace(&mut self, trace: &StoredTrace) {
        self.record_sample(TraceMetricSample::from(trace));
    }

    pub fn record_sample(&mut self, sample: TraceMetricSample<'_>) {
        self.total_requests = self.total_requests.saturating_add(1);

        if sample.has_error {
            self.error_requests = self.error_requests.saturating_add(1);
        } else if sample.cache_hit {
            self.cache_hits = self.cache_hits.saturating_add(1);
        } else {
            if sample.total_ms.is_finite() && sample.total_ms >= 0.0 {
                self.inference_count = self.inference_count.saturating_add(1);
                self.inference_total_ms_sum += sample.total_ms;
            }
            if let Some(ttft) = sample.ttft_ms {
                if ttft.is_finite() && ttft >= 0.0 {
                    self.global_ttft_ring.push(ttft);
                    self.global_ttft_ms_sum += ttft;
                    self.global_ttft_ms_count = self.global_ttft_ms_count.saturating_add(1);
                }
            }
            if let Some(tps) = sample.tok_per_sec {
                if tps.is_finite() && tps > 0.0 {
                    self.global_tok_per_sec_ring.push(tps);
                    self.global_tok_per_sec_sum += tps;
                    self.global_tok_per_sec_count = self.global_tok_per_sec_count.saturating_add(1);
                }
            }
        }

        let normalized_name = if sample.model.trim().is_empty() {
            "(unknown)"
        } else {
            sample.model.trim()
        };

        let bucket_name = if self.models.contains_key(normalized_name)
            || self.models.len() < MAX_TRACKED_MODELS
        {
            normalized_name
        } else {
            OVERFLOW_MODEL_BUCKET
        };

        let capacity = self.capacity;
        let entry = self
            .models
            .entry(bucket_name.to_string())
            .or_insert_with(|| ModelMetrics::new(bucket_name.to_string(), capacity));
        entry.record(sample);
    }

    pub fn total_requests(&self) -> u64 {
        self.total_requests
    }

    pub fn cache_hits(&self) -> u64 {
        self.cache_hits
    }

    pub fn cache_misses(&self) -> u64 {
        self.total_requests.saturating_sub(self.cache_hits)
    }

    pub fn error_requests(&self) -> u64 {
        self.error_requests
    }

    /// Global cache hit fraction in `0.0..=1.0`.
    pub fn cache_hit_rate(&self) -> f64 {
        if self.total_requests == 0 {
            0.0
        } else {
            self.cache_hits as f64 / self.total_requests as f64
        }
    }

    /// Global cache hit percentage in `0.0..=100.0`.
    pub fn cache_hit_percent(&self) -> f64 {
        self.cache_hit_rate() * 100.0
    }

    pub fn avg_ttft_ms(&self) -> Option<f64> {
        if self.global_ttft_ms_count == 0 {
            None
        } else {
            Some(self.global_ttft_ms_sum / self.global_ttft_ms_count as f64)
        }
    }

    pub fn avg_tok_per_sec(&self) -> Option<f64> {
        if self.global_tok_per_sec_count == 0 {
            None
        } else {
            Some(self.global_tok_per_sec_sum / self.global_tok_per_sec_count as f64)
        }
    }

    pub fn avg_inference_ms(&self) -> Option<f64> {
        if self.inference_count == 0 {
            None
        } else {
            Some(self.inference_total_ms_sum / self.inference_count as f64)
        }
    }

    pub fn global_ttft_ring(&self) -> &MetricRingBuffer {
        &self.global_ttft_ring
    }

    pub fn global_tok_per_sec_ring(&self) -> &MetricRingBuffer {
        &self.global_tok_per_sec_ring
    }

    pub fn model_metrics(&self, model: &str) -> Option<&ModelMetrics> {
        self.models.get(model)
    }

    pub fn models(&self) -> &BTreeMap<String, ModelMetrics> {
        &self.models
    }

    /// Total estimated inference seconds saved across all models via cache hits.
    pub fn estimated_saved_secs(&self) -> f64 {
        let global_avg = self.avg_inference_ms();
        self.models
            .values()
            .map(|m| m.estimated_saved_secs(global_avg))
            .sum()
    }

    pub fn snapshot(&self) -> MetricsSnapshot {
        let global_avg = self.avg_inference_ms();
        let models: Vec<ModelMetricsSnapshot> = self
            .models
            .values()
            .map(|m| m.snapshot(global_avg))
            .collect();
        let estimated_saved_secs: f64 = models.iter().map(|m| m.estimated_saved_secs).sum();
        MetricsSnapshot {
            total_requests: self.total_requests,
            cache_hits: self.cache_hits,
            cache_misses: self.cache_misses(),
            error_requests: self.error_requests,
            cache_hit_rate: self.cache_hit_rate(),
            avg_ttft_ms: self.avg_ttft_ms(),
            avg_tok_per_sec: self.avg_tok_per_sec(),
            estimated_saved_secs,
            models,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_inference<'a>(
        model: &'a str,
        ttft_ms: f64,
        total_ms: f64,
        tok_per_sec: f64,
    ) -> TraceMetricSample<'a> {
        TraceMetricSample {
            model,
            cache_hit: false,
            status_code: 200,
            has_error: false,
            ttft_ms: Some(ttft_ms),
            total_ms,
            tok_per_sec: Some(tok_per_sec),
            prompt_tokens: 16,
            completion_tokens: 32,
        }
    }

    fn sample_hit<'a>(
        model: &'a str,
        total_ms: f64,
        completion_tokens: u64,
    ) -> TraceMetricSample<'a> {
        TraceMetricSample {
            model,
            cache_hit: true,
            status_code: 200,
            has_error: false,
            ttft_ms: Some(total_ms),
            total_ms,
            tok_per_sec: None,
            prompt_tokens: 16,
            completion_tokens,
        }
    }

    #[test]
    fn empty_tracker_returns_zeroed_defaults() {
        let tracker = MetricsTracker::new();
        assert_eq!(tracker.total_requests(), 0);
        assert_eq!(tracker.cache_hits(), 0);
        assert_eq!(tracker.cache_misses(), 0);
        assert_eq!(tracker.error_requests(), 0);
        assert_eq!(tracker.cache_hit_rate(), 0.0);
        assert_eq!(tracker.cache_hit_percent(), 0.0);
        assert_eq!(tracker.avg_ttft_ms(), None);
        assert_eq!(tracker.avg_tok_per_sec(), None);
        assert_eq!(tracker.estimated_saved_secs(), 0.0);

        let snap = tracker.snapshot();
        assert!(snap.models.is_empty());
        assert_eq!(snap.estimated_saved_secs, 0.0);
    }

    #[test]
    fn ring_buffer_evicts_oldest_samples_and_converts_sparkline() {
        let mut ring = MetricRingBuffer::new(4);
        assert!(ring.is_empty());
        assert_eq!(ring.capacity(), 4);

        for v in [10.4, 20.6, 30.2, 40.8, 50.1, 60.9] {
            ring.push(v);
        }
        assert_eq!(ring.len(), 4);
        assert_eq!(ring.latest(), Some(60.9));
        assert_eq!(ring.as_sparkline_u64(), vec![30, 41, 50, 61]);
        let p50 = ring.percentile(0.50).expect("p50");
        let p95 = ring.percentile(0.95).expect("p95");
        assert!(p50 < p95, "expected p50 ({p50}) < p95 ({p95})");
        assert!((p50 - 45.45).abs() < 1e-6);

        // Non-finite and negative values must be ignored.
        ring.push(f64::NAN);
        ring.push(f64::INFINITY);
        ring.push(-5.0);
        assert_eq!(ring.as_sparkline_u64(), vec![30, 41, 50, 61]);

        // Capacity 0 clamps safely to 1.
        let mut min_ring = MetricRingBuffer::new(0);
        assert_eq!(min_ring.capacity(), 1);
        min_ring.push(12.0);
        min_ring.push(99.0);
        assert_eq!(min_ring.as_sparkline_u64(), vec![99]);
    }

    #[test]
    fn tracks_per_model_ttft_tok_per_sec_cache_rate_and_saved_seconds() {
        let mut tracker = MetricsTracker::with_capacity(3);

        // Model A: 2 inference misses (500ms, 700ms -> avg 600ms) + 2 hits (2ms, 4ms -> total 6ms)
        tracker.record_sample(sample_inference("qwen2.5:1.5b", 40.0, 500.0, 80.0));
        tracker.record_sample(sample_inference("qwen2.5:1.5b", 60.0, 700.0, 100.0));
        tracker.record_sample(sample_hit("qwen2.5:1.5b", 2.0, 32));
        tracker.record_sample(sample_hit("qwen2.5:1.5b", 4.0, 32));

        // Model B: 1 inference miss (1200ms) + 1 error (should not pollute TTFT/tok/s)
        tracker.record_sample(sample_inference("qwen2.5:7b", 180.0, 1200.0, 30.0));
        tracker.record_sample(TraceMetricSample {
            model: "qwen2.5:7b",
            cache_hit: false,
            status_code: 503,
            has_error: true,
            ttft_ms: Some(9999.0),
            total_ms: 9999.0,
            tok_per_sec: Some(1.0),
            prompt_tokens: 10,
            completion_tokens: 0,
        });

        assert_eq!(tracker.total_requests(), 6);
        assert_eq!(tracker.cache_hits(), 2);
        assert_eq!(tracker.cache_misses(), 4);
        assert_eq!(tracker.error_requests(), 1);
        assert!((tracker.cache_hit_rate() - (2.0 / 6.0)).abs() < 1e-9);
        assert!((tracker.avg_tok_per_sec().unwrap() - 70.0).abs() < 1e-9);
        assert!((tracker.avg_ttft_ms().unwrap() - (280.0 / 3.0)).abs() < 1e-9);

        // Model A saved = (600 * 2 - 6) / 1000 = 1.194s
        let snap = tracker.snapshot();
        assert_eq!(snap.models.len(), 2);
        assert_eq!(snap.models[0].model, "qwen2.5:1.5b");
        assert_eq!(snap.models[0].ttft_sparkline, vec![40, 60]);
        assert_eq!(snap.models[0].tok_per_sec_sparkline, vec![80, 100]);
        assert!((snap.models[0].estimated_saved_secs - 1.194).abs() < 1e-6);

        assert_eq!(snap.models[1].model, "qwen2.5:7b");
        assert_eq!(snap.models[1].error_requests, 1);
        assert_eq!(snap.models[1].ttft_sparkline, vec![180]);
        assert_eq!(snap.models[1].tok_per_sec_sparkline, vec![30]);
        assert_eq!(snap.models[1].estimated_saved_secs, 0.0);
        assert!((snap.estimated_saved_secs - 1.194).abs() < 1e-6);
    }

    #[test]
    fn saved_seconds_fallbacks_work_before_and_after_misses() {
        // Case 1: Only cache hits exist (no inference misses yet) -> falls back to completion token rate.
        let mut token_fallback = MetricsTracker::new();
        token_fallback.record_sample(sample_hit("cached-only", 5.0, 60));
        // 60 tokens / 30 tok/s = 2.0s minus 0.005s = 1.995s
        assert!((token_fallback.estimated_saved_secs() - 1.995).abs() < 1e-6);

        // Case 2: Hit on model B with no misses on B, while model A has 400ms miss -> uses global avg 400ms.
        let mut global_fallback = MetricsTracker::new();
        global_fallback.record_sample(sample_inference("model-a", 50.0, 400.0, 50.0));
        global_fallback.record_sample(sample_hit("model-b", 4.0, 10));
        assert!((global_fallback.estimated_saved_secs() - 0.396).abs() < 1e-6);

        // Case 3: Once model B observes a 1000ms miss, saved time upgrades automatically (order-independent).
        global_fallback.record_sample(sample_inference("model-b", 120.0, 1000.0, 25.0));
        assert!((global_fallback.estimated_saved_secs() - 0.996).abs() < 1e-6);

        // Case 4: Hit slower than average clamps to 0.0 (never negative).
        let mut clamped = MetricsTracker::new();
        clamped.record_sample(sample_inference("fast", 5.0, 10.0, 500.0));
        clamped.record_sample(sample_hit("fast", 25.0, 10));
        assert_eq!(clamped.estimated_saved_secs(), 0.0);
    }

    #[test]
    fn ingests_stored_trace_and_bounds_distinct_models() {
        let mut tracker = MetricsTracker::with_capacity(2);
        let stored = StoredTrace {
            id: "t-1".to_string(),
            ts: "2026-01-01T12:00:00Z".to_string(),
            backend: "ollama".to_string(),
            model: "  ".to_string(),
            endpoint: "/v1/chat/completions".to_string(),
            stream: true,
            cache_hit: false,
            status_code: 200,
            ttft_ms: Some(45.0),
            total_ms: 250.0,
            itl_p50_ms: Some(10.0),
            itl_p95_ms: Some(15.0),
            prompt_tokens: 12,
            completion_tokens: 24,
            usage_estimated: false,
            tok_per_sec: Some(96.0),
            has_tool_calls: false,
            request_json: "{}".to_string(),
            response_json: None,
            assembled_text: "hello".to_string(),
            tool_calls_json: None,
            error_msg: None,
        };
        tracker.record_stored_trace(&stored);
        assert!(tracker.model_metrics("(unknown)").is_some());

        // Stress-test distinct model cap so memory stays bounded.
        for i in 0..(MAX_TRACKED_MODELS + 25) {
            let name = format!("model-{i}");
            tracker.record_sample(sample_inference(&name, 20.0, 100.0, 50.0));
        }
        assert!(tracker.models().len() <= MAX_TRACKED_MODELS + 1);
        assert!(tracker.model_metrics(OVERFLOW_MODEL_BUCKET).is_some());
    }

    #[test]
    fn handles_extreme_f64_overflow_without_nan_or_inf() {
        let mut tracker = MetricsTracker::new();
        tracker.record_sample(sample_inference("huge", 10.0, f64::MAX / 2.0, 50.0));
        tracker.record_sample(sample_hit("huge", 1.0, 10));
        tracker.record_sample(sample_hit("huge", 1.0, 10));
        tracker.record_sample(sample_hit("huge", 1.0, 10));
        let saved = tracker.estimated_saved_secs();
        assert!(
            saved.is_finite() && saved >= 0.0,
            "expected finite non-negative saved secs, got {saved}"
        );
    }
}
