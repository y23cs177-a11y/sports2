from __future__ import annotations

import io
import json
import os
from functools import wraps
from pathlib import Path

import joblib
import pandas as pd
from flask import (
    Flask,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from openpyxl import Workbook
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from sqlalchemy import func

from config import REPORTS_DIR, SECRET_KEY, TRAINED_CART_PATH
from database import Course, Instructor, Prediction, SessionLocal, Student, init_db, seed_db
from preprocessing import preprocess_pipeline

app = Flask(__name__)
app.secret_key = SECRET_KEY

USERS = {
    "admin": {"password": "admin123", "role": "admin"},
    "instructor": {"password": "instructor123", "role": "instructor"},
    "student": {"password": "student123", "role": "student"},
}


def role_required(role: str):
    def decorator(f):
        @wraps(f)
        def wrapper(*args, **kwargs):
            if session.get("role") != role:
                return redirect(url_for("login"))
            return f(*args, **kwargs)

        return wrapper

    return decorator


@app.route("/", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        user = USERS.get(username)
        if user and user["password"] == password:
            session["user"] = username
            session["role"] = user["role"]
            return redirect(url_for(f"{user['role']}_dashboard"))
        error = "Invalid credentials"
    return render_template("login.html", error=error)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/admin")
@role_required("admin")
def admin_dashboard():
    with SessionLocal() as db:
        student_count = db.query(func.count(Student.id)).scalar()
        course_count = db.query(func.count(Course.id)).scalar()
        instructor_count = db.query(func.count(Instructor.id)).scalar()
        students = db.query(Student).all()
        courses = db.query(Course).all()
    return render_template(
        "admin.html",
        student_count=student_count,
        course_count=course_count,
        instructor_count=instructor_count,
        students=students,
        courses=courses,
    )


@app.route("/instructor")
@role_required("instructor")
def instructor_dashboard():
    with SessionLocal() as db:
        instructors = db.query(Instructor).all()
        courses = db.query(Course).all()
    return render_template("instructor.html", instructors=instructors, courses=courses)


@app.route("/student")
@role_required("student")
def student_dashboard():
    with SessionLocal() as db:
        students = db.query(Student).all()
    return render_template("student.html", students=students)


@app.route("/courses", methods=["POST"])
@role_required("admin")
def create_course():
    with SessionLocal() as db:
        db.add(
            Course(
                code=request.form["code"],
                title=request.form["title"],
                credit_hours=int(request.form["credit_hours"]),
                instructor_id=int(request.form["instructor_id"]),
            )
        )
        db.commit()
    return redirect(url_for("admin_dashboard"))


@app.route("/students", methods=["POST"])
@role_required("admin")
def create_student():
    with SessionLocal() as db:
        db.add(
            Student(
                student_code=request.form["student_code"],
                name=request.form["name"],
                email=request.form["email"],
                level=request.form["level"],
                sport=request.form["sport"],
                attendance_rate=float(request.form["attendance_rate"]),
                assignment_score=float(request.form["assignment_score"]),
                quiz_score=float(request.form["quiz_score"]),
                practical_score=float(request.form["practical_score"]),
            )
        )
        db.commit()
    return redirect(url_for("admin_dashboard"))


def student_to_feature_frame(student: Student) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "student_id": student.id,
                "student_name": student.name,
                "attendance_rate": student.attendance_rate,
                "assignment_score": student.assignment_score,
                "quiz_score": student.quiz_score,
                "practical_score": student.practical_score,
                "sport": student.sport,
                "student_level": student.level,
            }
        ]
    )


@app.route("/predict", methods=["GET", "POST"])
def predict():
    message = None
    recommendation = None
    with SessionLocal() as db:
        students = db.query(Student).all()
        if request.method == "POST":
            student_id = int(request.form["student_id"])
            student = db.query(Student).filter(Student.id == student_id).first()
            if student and Path(TRAINED_CART_PATH).exists():
                model = joblib.load(TRAINED_CART_PATH)
                features = preprocess_pipeline(student_to_feature_frame(student))
                features = features.drop(columns=["student_id", "student_name", "at_risk"], errors="ignore")
                model_columns = getattr(model, "feature_names_in_", features.columns)
                features = features.reindex(columns=model_columns, fill_value=0)
                pred = bool(model.predict(features)[0])
                prob = float(model.predict_proba(features)[0][1])
                db.add(Prediction(student_id=student.id, model_name="CART", prediction=pred, probability=prob))
                db.commit()
                message = f"At Risk: {pred} (probability={prob:.2f})"
                recommendation = (
                    "Provide remedial practical sessions and attendance interventions."
                    if pred
                    else "Maintain current support and provide advanced training opportunities."
                )
    return render_template("analytics.html", students=students, message=message, recommendation=recommendation)


@app.route("/analytics")
@role_required("admin")
def analytics_dashboard():
    metrics = {}
    metrics_file = REPORTS_DIR / "cart_metrics.json"
    if metrics_file.exists():
        with open(metrics_file, "r", encoding="utf-8") as fp:
            metrics = json.load(fp)
    return render_template("analytics.html", students=[], message=None, recommendation=None, metrics=metrics)


@app.route("/reports/pdf")
@role_required("admin")
def export_pdf_report():
    file_buffer = io.BytesIO()
    pdf = canvas.Canvas(file_buffer, pagesize=letter)
    pdf.drawString(72, 760, "Sports Course Management - Analytics Report")
    metrics_file = REPORTS_DIR / "cart_metrics.json"
    y = 730
    if metrics_file.exists():
        with open(metrics_file, "r", encoding="utf-8") as fp:
            metrics = json.load(fp)
        for key, value in metrics.items():
            pdf.drawString(72, y, f"{key}: {value}")
            y -= 20
    pdf.save()
    file_buffer.seek(0)
    return send_file(file_buffer, as_attachment=True, download_name="analytics_report.pdf", mimetype="application/pdf")


@app.route("/reports/excel")
@role_required("admin")
def export_excel_report():
    wb = Workbook()
    ws = wb.active
    ws.title = "Analytics"
    ws.append(["Metric", "Value"])
    metrics_file = REPORTS_DIR / "cart_metrics.json"
    if metrics_file.exists():
        with open(metrics_file, "r", encoding="utf-8") as fp:
            metrics = json.load(fp)
        for key, value in metrics.items():
            ws.append([key, str(value)])

    file_buffer = io.BytesIO()
    wb.save(file_buffer)
    file_buffer.seek(0)
    return send_file(
        file_buffer,
        as_attachment=True,
        download_name="analytics_report.xlsx",
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@app.route("/report")
def report_page():
    return render_template("report.html")


if __name__ == "__main__":
    init_db()
    seed_db()
    debug_mode = os.getenv("FLASK_DEBUG", "").lower() in {"1", "true", "yes"}
    app.run(debug=debug_mode, host="0.0.0.0", port=5000)
