const fs = require("fs");
const path = require("path");
const csv = require("csv-parser");
const { RandomForestRegression, createRng } = require("./lib/randomForest");

const DATA_PATH = path.join(__dirname, "crop_yield.csv");
const MODEL_DIR = path.join(__dirname, "model");

if (!fs.existsSync(MODEL_DIR)) {
  fs.mkdirSync(MODEL_DIR);
}

const rows = [];
console.log("Loading dataset...");

fs.createReadStream(DATA_PATH)
  .pipe(csv({ mapHeaders: ({ header }) => header.trim() }))
  .on("data", (row) => {
    const yieldVal = parseFloat(row.Yield);
    if (!isNaN(yieldVal)) {
      rows.push({
        Crop: (row.Crop || "").trim(),
        Crop_Year: parseFloat(row.Crop_Year) || 2015,
        Season: (row.Season || "").trim(),
        State: (row.State || "").trim(),
        Area: parseFloat(row.Area) || 0,
        Annual_Rainfall: parseFloat(row.Annual_Rainfall) || 0,
        Fertilizer: parseFloat(row.Fertilizer) || 0,
        Pesticide: parseFloat(row.Pesticide) || 0,
        Yield: yieldVal,
      });
    }
  })
  .on("end", () => {
    console.log(`Loaded ${rows.length} valid records.`);

    // 1. Encode text columns to numbers
    const encoders = { Crop: {}, Season: {}, State: {} };
    ["Crop", "Season", "State"].forEach((col) => {
      const uniqueVals = [...new Set(rows.map((r) => r[col]))].sort();
      uniqueVals.forEach((val, idx) => {
        encoders[col][val] = idx;
      });
    });

    // 2. Seeded Fisher-Yates shuffle & prepare feature matrix
    const rng = createRng(42);
    for (let i = rows.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = rows[i];
      rows[i] = rows[j];
      rows[j] = tmp;
    }

    const X = [];
    const y = [];

    rows.forEach((r) => {
      X.push([
        encoders.Crop[r.Crop],
        r.Crop_Year,
        encoders.Season[r.Season],
        encoders.State[r.State],
        r.Area,
        r.Annual_Rainfall,
        r.Fertilizer,
        r.Pesticide,
      ]);
      y.push(r.Yield);
    });

    // 3. 80/20 Train-Test Split
    const splitIndex = Math.floor(X.length * 0.8);
    const X_train = X.slice(0, splitIndex);
    const y_train = y.slice(0, splitIndex);
    const X_test = X.slice(splitIndex);
    const y_test = y.slice(splitIndex);

    console.log(`Training Random Forest on ${X_train.length} records...`);
    console.time("Training Time");

    // 4. Fast Random Forest Regression
    const rf = new RandomForestRegression({
      nEstimators: 25,
      maxDepth: 14,
      minSamplesLeaf: 4,
      maxFeatures: 0.75,
      sampleRatio: 0.8,
      seed: 42,
    });

    rf.train(X_train, y_train);
    console.timeEnd("Training Time");

    // 5. Evaluate Model
    console.log("Evaluating model...");
    const predictions = rf.predict(X_test);
    let sumAbsErr = 0;
    let sumSqErr = 0;
    const meanY = y_test.reduce((a, b) => a + b, 0) / y_test.length;
    let totalSumSq = 0;

    for (let i = 0; i < y_test.length; i++) {
      const err = y_test[i] - predictions[i];
      sumAbsErr += Math.abs(err);
      sumSqErr += err * err;
      totalSumSq += Math.pow(y_test[i] - meanY, 2);
    }

    const mae = sumAbsErr / y_test.length;
    const rmse = Math.sqrt(sumSqErr / y_test.length);
    const r2 = 1 - sumSqErr / totalSumSq;

    const metrics = {
      MAE: Number(mae.toFixed(4)),
      RMSE: Number(rmse.toFixed(4)),
      R2_Score: Number(r2.toFixed(4)),
      R2_Percentage: Number((r2 * 100).toFixed(2)),
      Training_Records: X_train.length,
      Testing_Records: X_test.length,
    };

    console.log("\n=== MODEL PERFORMANCE ===");
    console.table(metrics);

    // 6. Save Model & Metrics
    fs.writeFileSync(
      path.join(MODEL_DIR, "model.json"),
      JSON.stringify({ model: rf.toJSON(), encoders })
    );
    fs.writeFileSync(
      path.join(MODEL_DIR, "metrics.json"),
      JSON.stringify(metrics, null, 2)
    );

    console.log("Saved model/model.json and model/metrics.json successfully!");
  });