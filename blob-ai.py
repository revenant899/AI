import csv
from textblob import TextBlob
from pathlib import Path

INPUT_CSV = Path("assets/product-reviews.csv")

if not INPUT_CSV.exists():
	raise FileNotFoundError(f"Input file not found: {INPUT_CSV}")

with INPUT_CSV.open(newline="", encoding="utf-8") as inf:
	reader = csv.DictReader(inf)
	rows = list(reader)

if not rows:
	print("No reviews found in the CSV.")
else:
	fieldnames = reader.fieldnames[:] if reader.fieldnames else ["Review Text"]
	if "Sentiment" not in fieldnames:
		fieldnames += ["Sentiment", "Polarity"]

	with INPUT_CSV.open("w", newline="", encoding="utf-8") as outf:
		writer = csv.DictWriter(outf, fieldnames=fieldnames)
		writer.writeheader()

		for i, row in enumerate(rows, start=1):
			text = row.get("Review Text") or row.get("Review_Text") or row.get("Review") or ""
			text = text.strip()

			if text:
				blob = TextBlob(text)
				polarity = blob.sentiment.polarity
				if polarity > 0:
					label = "positive"
				elif polarity < 0:
					label = "negative"
				else:
					label = "neutral"
			else:
				polarity = 0.0
				label = "neutral"

			row["Sentiment"] = label
			row["Polarity"] = f"{polarity:.3f}"
			writer.writerow(row)

			print(f"{i}. {label.upper():8} (polarity={polarity:.3f}) - {text[:120]}")

	print(f"\nUpdated file: {INPUT_CSV}")