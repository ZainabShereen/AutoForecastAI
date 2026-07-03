from flask import Flask, render_template, request, session
from modules.forecast import run_forecast
import pandas as pd
import os
import numpy as np
from modules.pdf_report import generate_pdf_report

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


@app.route("/")
def home():
    return render_template("index.html")

@app.route("/forecast", methods=["POST"])
def forecast():

    filepath = request.form["filepath"]
    target_column = request.form["target_column"]
    df = pd.read_csv(filepath)

    print("=" * 60)
    print("APP.PY")
    print("File:", filepath)
    print("Shape:", df.shape)
    print(df.isnull().sum())
    print("Total Missing:", df.isnull().sum().sum())
    print("=" * 60)
    
    numeric_columns = df.select_dtypes(
        include=np.number
        ).columns.tolist()
    rows = len(df)
    columns = len(df.columns)

    missing_values = int(
        df.isnull().sum().sum()
    )

    duplicate_values = int(
        df.duplicated().sum()
    )

    preview = df.head().to_html(
        classes="table table-bordered",
        index=False
    )

    forecast_result = run_forecast(
        filepath,
        target_column
    )

    print("FORECAST RESULT =")
    print(forecast_result)

    pdf_path = generate_pdf_report(
        forecast_result
    )


    return render_template(
        "result.html",
        
        numeric_columns=numeric_columns,
        filepath=filepath,
        pdf_path=pdf_path,

        rows=rows,
        columns=columns,
        missing_values=missing_values,
        duplicate_values=duplicate_values,
        preview=preview,

        date_column=forecast_result["date_column"],
        target_column=forecast_result["target_column"],

        missing_fixed=forecast_result["missing_fixed"],
        duplicates_removed=forecast_result["duplicates_removed"],
        outliers_removed=forecast_result["outliers_removed"],

        best_model=forecast_result["best_model"],

        lr_rmse=forecast_result["lr_rmse"],
        exp_rmse=forecast_result["exp_rmse"],
        rf_rmse=forecast_result["rf_rmse"],
        xgb_rmse=forecast_result["xgb_rmse"],

        forecast=forecast_result["forecast"],
        chart=forecast_result["chart"]
    )


@app.route("/upload", methods=["POST"])
def upload():

    if "file" not in request.files:
        return "No file uploaded"

    file = request.files["file"]

    if file.filename == "":
        return "No file selected"

    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        file.filename
    )

    file.save(filepath)

    try:

        df = pd.read_csv(filepath)

        rows = len(df)
        columns = len(df.columns)

        missing_values = int(
            df.isnull().sum().sum()
        )

        duplicate_values = int(
            df.duplicated().sum()
        )

        preview = df.head().to_html(
            classes="table table-bordered",
            index=False
        )

        numeric_columns = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        return render_template(
            "result.html",

            rows=rows,
            columns=columns,

            numeric_columns=numeric_columns,
            filepath=filepath,

            missing_values=missing_values,
            duplicate_values=duplicate_values,

            preview=preview,

            date_column="Not Selected",
            target_column="Not Selected",

            missing_fixed=0,
            duplicates_removed=0,
            outliers_removed=0,

            best_model="Not Generated",

            lr_rmse="-",
            exp_rmse="-",
            rf_rmse="-",
            xgb_rmse="-",

            forecast=[],
            chart=""
        )

    except Exception as e:
        return f"Error : {str(e)}"
    
if __name__ == "__main__":
    app.run(
        debug=True,
        host="0.0.0.0",
        port=5000
        )