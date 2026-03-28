from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from .utils import search_associations_semantic
import json


def home(request):
    """Home page with navigation."""
    return render(request, 'dashboard/home.html')


def powerbi(request):
    """Power BI embedded report page."""
    return render(request, 'dashboard/powerbi.html')


def ml_hub(request):
    """ML Hub page - entry point to all ML models."""
    return render(request, 'dashboard/ml_hub.html')


def prediction(request):
    """ML Classification Prediction page - integrates with Hugging Face Spaces API."""
    return render(request, 'dashboard/prediction.html')


def prediction_regression(request):
    """ML Regression Prediction page - predicts Income: Other Sources."""
    return render(request, 'dashboard/prediction_regression.html')


def prediction_binary(request):
    """ML Binary Classification page - predicts Donation Range."""
    return render(request, 'dashboard/prediction_binary.html')


def prediction_xgboost(request):
    """ML XGBoost Regression page - predicts Gross Income."""
    return render(request, 'dashboard/prediction_xgboost.html')


def prediction_donations(request):
    """ML XGBoost Donations page - predicts Income: Donations."""
    return render(request, 'dashboard/prediction_donations.html')


def prediction_stacking(request):
    """ML Stacking Ensemble page - predicts Volunteer Class."""
    return render(request, 'dashboard/prediction_stacking.html')


def ml_monitoring(request):
    """ML Monitoring Dashboard - shows prediction stats and logs."""
    return render(request, 'dashboard/ml_monitoring.html')


def clustering(request):
    """Clustering visualization page - 3D view of association clusters."""
    return render(request, 'dashboard/clustering.html')


# ============== API Endpoints ==============

@csrf_exempt
def api_recommendations(request):
    """API endpoint for semantic search recommendations."""
    if request.method == "POST":
        try:
            data = json.loads(request.body)
            query = data.get("query", "")
            if not query:
                return JsonResponse({"error": "Empty query"}, status=400)
            
            # Search Pinecone (top 5 by default)
            results = search_associations_semantic(query, top_k=5)
            
            return JsonResponse({"results": results})
        except Exception as e:
            return JsonResponse({"error": str(e)}, status=500)
    return JsonResponse({"error": "Method not allowed"}, status=405)
