from django.shortcuts import render

from sentiment.predictor import predict_sentiment


def index(request):
    """Render the Indonesian sentiment analysis form and prediction output."""
    input_text = ""
    prediction = None
    error_message = None

    if request.method == "POST":
        input_text = request.POST.get("komentar", "").strip()
        if not input_text:
            error_message = "Masukkan kalimat atau komentar Bahasa Indonesia terlebih dahulu sebelum menganalisis."
        else:
            try:
                prediction = predict_sentiment(input_text)
            except (ValueError, FileNotFoundError) as exc:
                error_message = str(exc)

    return render(
        request,
        "sentiment/index.html",
        {
            "input_text": input_text,
            "prediction": prediction,
            "error_message": error_message,
        },
    )
