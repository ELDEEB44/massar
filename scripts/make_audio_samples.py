from pathlib import Path

SAMPLES = {
    "01_introduction": "Hello, I'm your interviewer today. We'll go through five questions for the Data Analyst role. "
                       "Take your time, and explain your reasoning as you answer.",
    "02_technical_question": "Explain the difference between an inner join and a left join, and when a left join produces nulls.",
    "03_feedback": "Good answer. You covered inner joins, left joins and nulls clearly. "
                   "To make it stronger, say how you would check that the join didn't duplicate rows.",
}


def main(out: Path = Path(__file__).resolve().parent.parent / "assets" / "audio_samples") -> None:
    import pyttsx3

    out.mkdir(parents=True, exist_ok=True)
    engine = pyttsx3.init()
    engine.setProperty("rate", 165)
    for name, text in SAMPLES.items():
        engine.save_to_file(text, str(out / f"{name}.wav"))
    engine.runAndWait()
    print("Wrote", ", ".join(f"{n}.wav" for n in SAMPLES), "to", out)


if __name__ == "__main__":
    main()
