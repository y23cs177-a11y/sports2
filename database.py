from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from config import DATABASE_URL


class Base(DeclarativeBase):
    pass


class Enrollment(Base):
    __tablename__ = "enrollments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("students.id"))
    course_id: Mapped[int] = mapped_column(ForeignKey("courses.id"))


class Student(Base):
    __tablename__ = "students"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    student_code: Mapped[str] = mapped_column(String(30), unique=True)
    name: Mapped[str] = mapped_column(String(120))
    email: Mapped[str] = mapped_column(String(120), unique=True)
    level: Mapped[str] = mapped_column(String(40))
    sport: Mapped[str] = mapped_column(String(80))
    attendance_rate: Mapped[float] = mapped_column(Float)
    assignment_score: Mapped[float] = mapped_column(Float)
    quiz_score: Mapped[float] = mapped_column(Float)
    practical_score: Mapped[float] = mapped_column(Float)
    courses: Mapped[list["Course"]] = relationship(secondary="enrollments", back_populates="students")


class Instructor(Base):
    __tablename__ = "instructors"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120))
    email: Mapped[str] = mapped_column(String(120), unique=True)
    specialization: Mapped[str] = mapped_column(String(80))
    courses: Mapped[list["Course"]] = relationship(back_populates="instructor")


class Course(Base):
    __tablename__ = "courses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    code: Mapped[str] = mapped_column(String(30), unique=True)
    title: Mapped[str] = mapped_column(String(120))
    credit_hours: Mapped[int] = mapped_column(Integer)
    instructor_id: Mapped[int] = mapped_column(ForeignKey("instructors.id"))
    instructor: Mapped[Instructor] = relationship(back_populates="courses")
    students: Mapped[list[Student]] = relationship(secondary="enrollments", back_populates="courses")


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("students.id"))
    model_name: Mapped[str] = mapped_column(String(30))
    prediction: Mapped[bool] = mapped_column(Boolean)
    probability: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    report_type: Mapped[str] = mapped_column(String(40))
    file_path: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


engine = create_engine(DATABASE_URL, echo=False, future=True)
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def seed_db() -> None:
    with Session(engine) as session:
        if session.query(Student).count() > 0:
            return

        instructors = [
            Instructor(name="Maya Singh", email="maya.singh@sports.edu", specialization="Athletics"),
            Instructor(name="Liam Chen", email="liam.chen@sports.edu", specialization="Swimming"),
        ]
        session.add_all(instructors)
        session.flush()

        courses = [
            Course(code="SP101", title="Foundations of Sports Science", credit_hours=3, instructor_id=instructors[0].id),
            Course(code="SP205", title="Performance Analytics", credit_hours=4, instructor_id=instructors[1].id),
        ]
        session.add_all(courses)
        session.flush()

        students = [
            Student(
                student_code="STU001",
                name="Aarav Patel",
                email="aarav.patel@sports.edu",
                level="Undergraduate",
                sport="Athletics",
                attendance_rate=88,
                assignment_score=81,
                quiz_score=79,
                practical_score=84,
            ),
            Student(
                student_code="STU002",
                name="Noah Martinez",
                email="noah.martinez@sports.edu",
                level="Undergraduate",
                sport="Swimming",
                attendance_rate=61,
                assignment_score=59,
                quiz_score=55,
                practical_score=60,
            ),
        ]
        session.add_all(students)
        session.flush()

        session.add_all(
            [
                Enrollment(student_id=students[0].id, course_id=courses[0].id),
                Enrollment(student_id=students[0].id, course_id=courses[1].id),
                Enrollment(student_id=students[1].id, course_id=courses[0].id),
            ]
        )
        session.commit()
