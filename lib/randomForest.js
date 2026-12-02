/**
 * Fast, lightweight Random Forest Regressor in pure Node.js.
 * Uses O(N log N) sorted prefix-sum split finding for fast training on large CSV datasets.
 */

function createRng(seed = 42) {
  let state = seed >>> 0;
  return function next() {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function mean(arr) {
  let sum = 0;
  for (let i = 0; i < arr.length; i++) sum += arr[i];
  return arr.length ? sum / arr.length : 0;
}

class DecisionTreeRegressor {
  constructor(options = {}) {
    this.maxDepth = options.maxDepth ?? 12;
    this.minSamplesLeaf = options.minSamplesLeaf ?? 4;
    this.maxFeatures = options.maxFeatures ?? null;
    this.rng = options.rng || Math.random;
    this.root = null;
  }

  train(X, y, indices) {
    const nFeatures = X[0].length;
    const maxFeat = this.maxFeatures
      ? Math.min(nFeatures, this.maxFeatures)
      : nFeatures;
    this.root = this._buildNode(X, y, indices, 0, nFeatures, maxFeat);
  }

  _buildNode(X, y, indices, depth, nFeatures, maxFeat) {
    const n = indices.length;
    let totalSum = 0;
    let totalSumSq = 0;
    for (let i = 0; i < n; i++) {
      const val = y[indices[i]];
      totalSum += val;
      totalSumSq += val * val;
    }

    const nodeValue = totalSum / n;
    if (depth >= this.maxDepth || n < this.minSamplesLeaf * 2) {
      return { v: nodeValue };
    }

    const totalSse = totalSumSq - (totalSum * totalSum) / n;
    if (totalSse <= 1e-12) {
      return { v: nodeValue };
    }

    // Pick random subset of features without replacement
    const featurePool = [];
    for (let f = 0; f < nFeatures; f++) featurePool.push(f);
    for (let i = 0; i < maxFeat; i++) {
      const j = i + Math.floor(this.rng() * (nFeatures - i));
      const tmp = featurePool[i];
      featurePool[i] = featurePool[j];
      featurePool[j] = tmp;
    }

    let bestScore = Infinity;
    let bestFeature = -1;
    let bestThreshold = 0;

    // Reusable buffers for sorting indices by feature value
    const pairs = new Array(n);

    for (let fi = 0; fi < maxFeat; fi++) {
      const col = featurePool[fi];
      for (let i = 0; i < n; i++) {
        const idx = indices[i];
        pairs[i] = { x: X[idx][col], y: y[idx] };
      }
      pairs.sort((a, b) => a.x - b.x);

      let leftSum = 0;
      let leftSumSq = 0;

      for (let i = 0; i < n - 1; i++) {
        const py = pairs[i].y;
        leftSum += py;
        leftSumSq += py * py;

        const leftCount = i + 1;
        const rightCount = n - leftCount;

        // Only split between distinct feature values and respect minSamplesLeaf
        if (
          pairs[i].x === pairs[i + 1].x ||
          leftCount < this.minSamplesLeaf ||
          rightCount < this.minSamplesLeaf
        ) {
          continue;
        }

        const rightSum = totalSum - leftSum;
        const rightSumSq = totalSumSq - leftSumSq;

        const leftSse = leftSumSq - (leftSum * leftSum) / leftCount;
        const rightSse = rightSumSq - (rightSum * rightSum) / rightCount;
        const score = leftSse + rightSse;

        if (score < bestScore) {
          bestScore = score;
          bestFeature = col;
          bestThreshold = (pairs[i].x + pairs[i + 1].x) * 0.5;
        }
      }
    }

    if (bestFeature === -1 || bestScore >= totalSse - 1e-12) {
      return { v: nodeValue };
    }

    const leftIdx = [];
    const rightIdx = [];
    for (let i = 0; i < n; i++) {
      const idx = indices[i];
      if (X[idx][bestFeature] <= bestThreshold) {
        leftIdx.push(idx);
      } else {
        rightIdx.push(idx);
      }
    }

    if (leftIdx.length === 0 || rightIdx.length === 0) {
      return { v: nodeValue };
    }

    return {
      f: bestFeature,
      t: bestThreshold,
      l: this._buildNode(X, y, leftIdx, depth + 1, nFeatures, maxFeat),
      r: this._buildNode(X, y, rightIdx, depth + 1, nFeatures, maxFeat),
    };
  }

  predictOne(row) {
    let node = this.root;
    while (node.f !== undefined) {
      node = row[node.f] <= node.t ? node.l : node.r;
    }
    return node.v;
  }

  toJSON() {
    return this.root;
  }

  static fromJSON(root) {
    const tree = new DecisionTreeRegressor();
    tree.root = root;
    return tree;
  }
}

class RandomForestRegression {
  constructor(options = {}) {
    this.nEstimators = options.nEstimators ?? 25;
    this.maxDepth = options.maxDepth ?? 14;
    this.minSamplesLeaf = options.minSamplesLeaf ?? 4;
    this.maxFeatures = options.maxFeatures ?? 0.75;
    this.sampleRatio = options.sampleRatio ?? 0.8;
    this.seed = options.seed ?? 42;
    this.trees = [];
  }

  train(X, y) {
    if (!X.length) throw new Error("Training data cannot be empty.");
    const nRows = X.length;
    const nCols = X[0].length;
    const rng = createRng(this.seed);

    const maxFeat =
      this.maxFeatures <= 1
        ? Math.max(1, Math.round(nCols * this.maxFeatures))
        : Math.min(nCols, Math.round(this.maxFeatures));
    const sampleSize = Math.max(1, Math.floor(nRows * this.sampleRatio));

    this.trees = [];
    for (let t = 0; t < this.nEstimators; t++) {
      const indices = new Array(sampleSize);
      for (let i = 0; i < sampleSize; i++) {
        indices[i] = Math.floor(rng() * nRows);
      }
      const tree = new DecisionTreeRegressor({
        maxDepth: this.maxDepth,
        minSamplesLeaf: this.minSamplesLeaf,
        maxFeatures: maxFeat,
        rng,
      });
      tree.train(X, y, indices);
      this.trees.push(tree);
    }
  }

  predict(rows) {
    return rows.map((row) => {
      const preds = new Array(this.trees.length);
      for (let i = 0; i < this.trees.length; i++) {
        preds[i] = this.trees[i].predictOne(row);
      }
      return mean(preds);
    });
  }

  toJSON() {
    return {
      name: "FastRFRegression",
      nEstimators: this.nEstimators,
      trees: this.trees.map((t) => t.toJSON()),
    };
  }

  static load(json) {
    if (!json || json.name !== "FastRFRegression" || !Array.isArray(json.trees)) {
      throw new Error("Invalid saved model format. Please re-run 'npm run train'.");
    }
    const rf = new RandomForestRegression({ nEstimators: json.nEstimators });
    rf.trees = json.trees.map((root) => DecisionTreeRegressor.fromJSON(root));
    return rf;
  }
}

module.exports = { RandomForestRegression, createRng };
