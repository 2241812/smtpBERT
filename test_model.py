from src.models.model_loader import predict_url
print('Testing model loader...')
result = predict_url('http://google.com')
print('Google.com prediction:', result)