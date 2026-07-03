from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image
)

from reportlab.lib.styles import getSampleStyleSheet
import os

def generate_pdf_report(data):
    os.makedirs(
        "static/reports",
        exist_ok=True
        )

    pdf_path = "static/reports/forecast_report.pdf"

    doc = SimpleDocTemplate(pdf_path)

    styles = getSampleStyleSheet()

    elements = []

    elements.append(
        Paragraph(
            "AutoForecastAI Report",
            styles["Title"]
        )
    )

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            f"Date Column : {data['date_column']}",
            styles["BodyText"]
        )
    )

    elements.append(
        Paragraph(
            f"Target Column : {data['target_column']}",
            styles["BodyText"]
        )
    )

    elements.append(Spacer(1, 10))

    elements.append(
        Paragraph(
            "<b>Data Cleaning Report</b>",
            styles["Heading2"]
        )
    )

    elements.append(
        Paragraph(
            f"Missing Fixed : {data['missing_fixed']}",
            styles["BodyText"]
        )
    )

    elements.append(
        Paragraph(
            f"Duplicates Removed : {data['duplicates_removed']}",
            styles["BodyText"]
        )
    )

    elements.append(
        Paragraph(
            f"Outliers Removed : {data['outliers_removed']}",
            styles["BodyText"]
        )
    )

    elements.append(Spacer(1, 15))

    elements.append(
        Paragraph(
            f"Best Model : {data['best_model']}",
            styles["Heading2"]
        )
    )

    elements.append(
        Paragraph(
            f"Linear Regression RMSE : {data['lr_rmse']}",
            styles["BodyText"]
        )
    )

    elements.append(
        Paragraph(
            f"Exponential Smoothing RMSE : {data['exp_rmse']}",
            styles["BodyText"]
        )
    )

    elements.append(
        Paragraph(
            f"Random Forest RMSE : {data['rf_rmse']}",
            styles["BodyText"]
        )
    )

    elements.append(
        Paragraph(
            f"XGBoost RMSE : {data['xgb_rmse']}",
            styles["BodyText"]
        )
    )

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            "<b>Future Predictions</b>",
            styles["Heading2"]
        )
    )

    for value in data["forecast"]:
        elements.append(
            Paragraph(
                str(value),
                styles["BodyText"]
            )
        )

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            "<b>Forecast Graph</b>",
            styles["Heading2"]
        )
    )

    elements.append(
        Image(
            data["chart"],
            width=400,
            height=220
        )
    )

    doc.build(elements)

    return pdf_path