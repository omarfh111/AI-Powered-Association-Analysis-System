from django.urls import path
from . import views

app_name = 'dashboard'

urlpatterns = [
    # Main Pages
    path('', views.home, name='home'),
    path('powerbi/', views.powerbi, name='powerbi'),
    
    # ML Prediction pages
    path('ml/', views.ml_hub, name='ml_hub'),
    path('prediction/', views.prediction, name='prediction'),
    path('prediction-regression/', views.prediction_regression, name='prediction_regression'),
    path('prediction-binary/', views.prediction_binary, name='prediction_binary'),
    path('prediction-xgboost/', views.prediction_xgboost, name='prediction_xgboost'),
    path('prediction-donations/', views.prediction_donations, name='prediction_donations'),
    path('prediction-stacking/', views.prediction_stacking, name='prediction_stacking'),
    path('ml-monitoring/', views.ml_monitoring, name='ml_monitoring'),
    path('clustering/', views.clustering, name='clustering'),
    
    # API endpoints
    path('api/recommendations/', views.api_recommendations, name='api_recommendations'),
]
