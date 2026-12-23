// One owner, bounded volatile history. Keep neither arguments nor tool results.
// The decision uses only completed past pairs, including skipped pairs.
export type ToolWindowStats = {
	reason: 'send' | 'cold' | 'short' | 'finished' | 'depth' | 'timing' | 'interrupted' | 'suppressed';
	samples: number;
	budgetMs: number;
	boundMs: number;
	gapMs: number;
};

type Sample = { duration: number; gap: number; at: number };
export type ToolPair = {
	key: string;
	firstEnd: number;
	secondStart: number;
	stats: ToolWindowStats;
};

// Upper envelope of measured /control times in the 0546 pilot. A one-third
// share of the 2058 ms cancellation cost is a QSA safety margin at N=3,
// not an estimate of the probability or universal cost of a miss.
function budget(depth: number) {
	if (!Number.isSafeInteger(depth) || depth < 1 || depth > 131008) return 0;
	if (depth <= 32704) return 5000;
	// Usage counts are estimates of the live H. Take the slower dense
	// cost for the whole transition around H + 2048 = 65536.
	if (depth <= 63488 + 256) return 7400;
	return 3100 + Math.ceil(2059 / 3);
}

export class ToolWindow {
	private history = new Map<string, Sample[]>();

	reset() {
		this.history.clear();
	}

	begin(operation: number, bytes: number, depth: number, firstEnd: number, secondStart: number) {
		const budgetMs = budget(depth);
		// The second result's length is not known at decision time.
		const size = bytes < 4096 ? 0 : bytes < 16384 ? 1 : 2;
		const key = [operation, size, budgetMs].join('/');
		const stats: ToolWindowStats = {
			reason: budgetMs ? 'suppressed' : 'depth',
			samples: 0,
			budgetMs,
			boundMs: 0,
			gapMs: 0
		};
		return { key, firstEnd, secondStart, stats };
	}

	// Call at the last possible instant before fetch, after serialization.
	decide(p: ToolPair, now: number) {
		const s = p.stats;
		if (!s.budgetMs) return false;
		if (!Number.isFinite(now) || !(now >= p.firstEnd && p.firstEnd >= p.secondStart && p.secondStart >= 0)) {
			s.reason = 'timing';
			return false;
		}
		const rows = this.recent(p.key, now);
		s.samples = rows.length;
		if (rows.length < 3) {
			s.reason = 'cold';
			return false;
		}
		// Charge both elapsed overlap and any delay converting the wire prefix.
		// A single short or reverse-order observation vetoes the next attempt.
		const elapsed = now - p.secondStart;
		const prep = now - p.firstEnd;
		s.boundMs = Math.max(0, Math.floor(Math.min(...rows.map((r) => Math.min(r.duration - elapsed, r.gap - prep)))));
		s.reason = s.boundMs > s.budgetMs ? 'send' : 'short';
		return s.reason === 'send';
	}

	finish(p: ToolPair, secondEnd: number, duration: number, valid = true): ToolWindowStats {
		const s = p.stats;
		if (!valid) {
			this.reset();
			return { ...s, reason: 'interrupted' };
		}
		if (!s.budgetMs) return s;
		if (!(Number.isFinite(duration) && duration >= 0 && Number.isFinite(secondEnd) &&
			secondEnd >= p.secondStart && p.firstEnd >= p.secondStart && p.secondStart >= 0 &&
			Number.isFinite(p.firstEnd))) {
			this.history.delete(p.key);
			return { ...s, reason: 'timing' };
		}
		const gap = Math.max(0, Math.min(secondEnd - p.firstEnd, duration - (p.firstEnd - p.secondStart)));
		const at = Math.max(p.firstEnd, secondEnd);
		const rows = this.recent(p.key, at);
		if (s.reason === 'suppressed') {
			s.samples = rows.length;
			s.reason = 'finished';
		}
		s.gapMs = Math.floor(gap);
		rows.push({ duration, gap, at });
		if (!this.history.has(p.key) && this.history.size >= 32) {
			const oldest = this.history.keys().next().value;
			if (oldest !== undefined) this.history.delete(oldest);
		}
		this.history.set(p.key, rows.slice(-3));
		return s;
	}

	private recent(key: string, now: number) {
		return (this.history.get(key) ?? []).filter((r) => now >= r.at && now - r.at < 120000);
	}
}
