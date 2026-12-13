from __future__ import annotations

import json
import os
from datetime import datetime, timezone

from sqlalchemy import JSON, CheckConstraint, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker


def _now():
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class InterviewSession(Base):
    __tablename__ = "interview_sessions"
    id: Mapped[int] = mapped_column(primary_key=True)
    candidate: Mapped[str] = mapped_column(String(120))
    role: Mapped[str] = mapped_column(String(80))
    level: Mapped[str] = mapped_column(String(20))
    kind: Mapped[str] = mapped_column(String(20))
    difficulty_mode: Mapped[str] = mapped_column(String(20))
    total_questions: Mapped[int] = mapped_column(Integer)
    provider: Mapped[str] = mapped_column(String(80))
    status: Mapped[str] = mapped_column(String(20), default="active")
    overall_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    questions: Mapped[list["InterviewQuestion"]] = relationship(back_populates="session", cascade="all, delete-orphan")
    report: Mapped["InterviewReport | None"] = relationship(back_populates="session", cascade="all, delete-orphan")
    __table_args__ = (
        CheckConstraint("status in ('active','completed')", name="ck_status"),
        CheckConstraint("total_questions between 1 and 20", name="ck_total"),
    )


class InterviewQuestion(Base):
    __tablename__ = "interview_questions"
    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("interview_sessions.id", ondelete="CASCADE"), index=True)
    number: Mapped[int] = mapped_column(Integer)
    bank_id: Mapped[str] = mapped_column(String(60))
    text: Mapped[str] = mapped_column(Text)
    topic: Mapped[str] = mapped_column(String(40))
    difficulty: Mapped[str] = mapped_column(String(10))
    source: Mapped[str] = mapped_column(String(20))
    session: Mapped[InterviewSession] = relationship(back_populates="questions")
    answer: Mapped["CandidateAnswer | None"] = relationship(back_populates="question", cascade="all, delete-orphan")


class CandidateAnswer(Base):
    __tablename__ = "candidate_answers"
    id: Mapped[int] = mapped_column(primary_key=True)
    question_id: Mapped[int] = mapped_column(ForeignKey("interview_questions.id", ondelete="CASCADE"), unique=True)
    text: Mapped[str] = mapped_column(Text)
    mode: Mapped[str] = mapped_column(String(12))
    word_count: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    question: Mapped[InterviewQuestion] = relationship(back_populates="answer")
    evaluation: Mapped["AnswerEvaluation | None"] = relationship(back_populates="answer", cascade="all, delete-orphan")


class AnswerEvaluation(Base):
    __tablename__ = "answer_evaluations"
    id: Mapped[int] = mapped_column(primary_key=True)
    answer_id: Mapped[int] = mapped_column(ForeignKey("candidate_answers.id", ondelete="CASCADE"), unique=True)
    technical: Mapped[float] = mapped_column(Float)
    relevance: Mapped[float] = mapped_column(Float)
    depth: Mapped[float] = mapped_column(Float)
    problem_solving: Mapped[float] = mapped_column(Float)
    communication: Mapped[float] = mapped_column(Float)
    completeness: Mapped[float] = mapped_column(Float)
    overall: Mapped[float] = mapped_column(Float)
    details: Mapped[dict] = mapped_column(JSON)
    answer: Mapped[CandidateAnswer] = relationship(back_populates="evaluation")
    experts: Mapped[list["ExpertEvaluation"]] = relationship(back_populates="evaluation", cascade="all, delete-orphan")
    __table_args__ = tuple(CheckConstraint(f"{c} between 0 and 100", name=f"ck_{c}") for c in
                           ("technical", "relevance", "depth", "problem_solving", "communication", "completeness", "overall"))


class ExpertEvaluation(Base):
    __tablename__ = "expert_evaluations"
    id: Mapped[int] = mapped_column(primary_key=True)
    evaluation_id: Mapped[int] = mapped_column(ForeignKey("answer_evaluations.id", ondelete="CASCADE"), index=True)
    expert: Mapped[str] = mapped_column(String(40))
    router_weight: Mapped[float] = mapped_column(Float)
    scores: Mapped[dict] = mapped_column(JSON)
    evaluation: Mapped[AnswerEvaluation] = relationship(back_populates="experts")


class InterviewReport(Base):
    __tablename__ = "interview_reports"
    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("interview_sessions.id", ondelete="CASCADE"), unique=True)
    data: Mapped[dict] = mapped_column(JSON)
    session: Mapped[InterviewSession] = relationship(back_populates="report")


class StudyMission(Base):
    __tablename__ = "study_missions"
    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("interview_sessions.id", ondelete="CASCADE"), unique=True, index=True)
    days: Mapped[int] = mapped_column(Integer)
    daily_minutes: Mapped[int] = mapped_column(Integer)
    estimated_minutes: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(20), default="active")
    tasks: Mapped[list["StudyTask"]] = relationship(back_populates="mission", cascade="all, delete-orphan")
    __table_args__ = (
        CheckConstraint("days in (7,14)", name="ck_mission_days"),
        CheckConstraint("daily_minutes in (30,60,120)", name="ck_mission_minutes"),
        CheckConstraint("status in ('active','completed','paused')", name="ck_mission_status"),
    )


class StudyTask(Base):
    __tablename__ = "study_tasks"
    id: Mapped[int] = mapped_column(primary_key=True)
    mission_id: Mapped[int] = mapped_column(ForeignKey("study_missions.id", ondelete="CASCADE"), index=True)
    day: Mapped[int] = mapped_column(Integer)
    task_type: Mapped[str] = mapped_column(String(20))
    title: Mapped[str] = mapped_column(Text)
    linked_concept: Mapped[str] = mapped_column(String(120))
    reason: Mapped[str] = mapped_column(Text)
    estimated_minutes: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(20), default="pending")
    area_type: Mapped[str] = mapped_column(String(20))
    question_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    mission: Mapped["StudyMission"] = relationship(back_populates="tasks")
    __table_args__ = (
        CheckConstraint("task_type in ('learn','practise','answer','review')", name="ck_task_type"),
        CheckConstraint("status in ('pending','done','skipped')", name="ck_task_status"),
    )


class Store:
    def __init__(self, url: str | None = None):
        self.engine = create_engine(url or os.getenv("MASAAR_DB_URL", "sqlite:///masaar.db"), future=True)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(self.engine, expire_on_commit=False)

    def create_session(self, cfg: dict, provider: str) -> int:
        with self.Session.begin() as db:
            s = InterviewSession(candidate=cfg["candidate"], role=cfg["role"], level=cfg["level"], kind=cfg["kind"],
                                 difficulty_mode=cfg["difficulty_mode"], total_questions=cfg["total"], provider=provider)
            db.add(s)
            db.flush()
            return s.id

    def save_answer(self, session_id: int, item: dict) -> None:
        ev = item["evaluation"]
        with self.Session.begin() as db:
            q = InterviewQuestion(session_id=session_id, number=item["number"], bank_id=item["question_id"], text=item["question"],
                                  topic=item["topic"], difficulty=item["difficulty"], source=item["source"])
            a = CandidateAnswer(question=q, text=item["answer"], mode=item["mode"], word_count=len(item["answer"].split()))
            e = AnswerEvaluation(answer=a, details=json.loads(json.dumps(ev, default=str)),
                                 **{k: ev[k] for k in ("technical", "relevance", "depth", "problem_solving", "communication", "completeness", "overall")})
            if ev.get("moe"):
                for name, w in ev["moe"]["weights"].items():
                    e.experts.append(ExpertEvaluation(expert=name, router_weight=w, scores=ev["moe"]["experts"][name]))
            db.add(q)

    def complete(self, session_id: int, report: dict) -> None:
        with self.Session.begin() as db:
            s = db.get(InterviewSession, session_id)
            s.status, s.overall_score, s.completed_at = "completed", report["overall_score"], _now()
            db.add(InterviewReport(session_id=session_id, data=json.loads(json.dumps(report, default=str))))

    def sessions(self) -> list[dict]:
        with self.Session() as db:
            rows = db.scalars(select(InterviewSession).order_by(InterviewSession.id.desc())).all()
            return [{"id": r.id, "candidate": r.candidate, "role": r.role, "level": r.level, "kind": r.kind, "status": r.status,
                     "overall_score": r.overall_score, "created_at": r.created_at, "provider": r.provider} for r in rows]

    def report(self, session_id: int) -> dict | None:
        with self.Session() as db:
            r = db.scalar(select(InterviewReport).where(InterviewReport.session_id == session_id))
            return r.data if r else None

    def answered(self, limit: int = 200) -> list[dict]:
        with self.Session() as db:
            rows = db.execute(
                select(InterviewQuestion.text, CandidateAnswer.text, AnswerEvaluation.overall, AnswerEvaluation.details)
                .join(CandidateAnswer, CandidateAnswer.question_id == InterviewQuestion.id)
                .join(AnswerEvaluation, AnswerEvaluation.answer_id == CandidateAnswer.id)
                .order_by(AnswerEvaluation.id.desc()).limit(limit)
            ).all()
            return [{"question": q, "answer": a, "overall": o, "details": d} for q, a, o, d in rows]

    def save_study_mission(self, session_id: int, mission: dict) -> int:
        with self.Session.begin() as db:
            existing = db.scalar(select(StudyMission).where(StudyMission.session_id == session_id))
            if existing:
                for task in existing.tasks:
                    db.delete(task)
                existing.days = mission["days"]
                existing.daily_minutes = mission["daily_minutes"]
                existing.estimated_minutes = mission["estimated_minutes"]
                existing.status = "active"
                db.flush()
                mission_row = existing
            else:
                mission_row = StudyMission(
                    session_id=session_id,
                    days=mission["days"],
                    daily_minutes=mission["daily_minutes"],
                    estimated_minutes=mission["estimated_minutes"],
                )
                db.add(mission_row)
                db.flush()
            for day in mission["plan"]:
                for task in day["tasks"]:
                    db.add(StudyTask(
                        mission_id=mission_row.id,
                        day=day["day"],
                        task_type=task["type"],
                        title=task["title"],
                        linked_concept=task["linked_concept"],
                        reason=task["reason"],
                        estimated_minutes=task["minutes"],
                        status=task["status"],
                        area_type=task["area_type"],
                        question_number=task.get("question_number"),
                    ))
            return mission_row.id

    def study_mission(self, session_id: int) -> dict | None:
        with self.Session() as db:
            mission = db.scalar(select(StudyMission).where(StudyMission.session_id == session_id))
            if not mission:
                return None
            grouped: dict[int, list[dict]] = {}
            tasks = db.scalars(
                select(StudyTask).where(StudyTask.mission_id == mission.id).order_by(StudyTask.day, StudyTask.id)
            )
            for task in tasks:
                grouped.setdefault(task.day, []).append({
                    "id": task.id,
                    "type": task.task_type,
                    "title": task.title,
                    "minutes": task.estimated_minutes,
                    "area_type": task.area_type,
                    "linked_concept": task.linked_concept,
                    "question_number": task.question_number,
                    "reason": task.reason,
                    "status": task.status,
                })
            done = sum(task["status"] == "done" for tasks in grouped.values() for task in tasks)
            total = sum(len(tasks) for tasks in grouped.values())
            return {
                "id": mission.id,
                "days": mission.days,
                "daily_minutes": mission.daily_minutes,
                "estimated_minutes": mission.estimated_minutes,
                "status": mission.status,
                "done": done,
                "total": total,
                "progress": round(100 * done / max(total, 1), 1),
                "plan": [{"day": day, "tasks": tasks} for day, tasks in sorted(grouped.items())],
            }

    def set_task_status(self, task_id: int, status: str) -> None:
        if status not in ("pending", "done", "skipped"):
            raise ValueError("invalid task status")
        with self.Session.begin() as db:
            task = db.get(StudyTask, task_id)
            if task:
                task.status = status
