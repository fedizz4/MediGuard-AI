from confluent_kafka import Producer
import json
import time
from datetime import datetime

# 1. Configuration du producteur Kafka
# On se connecte à notre conteneur Kafka local sur le port 9092
conf = {'bootstrap.servers': 'localhost:9092'}
producer = Producer(conf)

print("📡 Connexion au broker Kafka...")

# Fonction de rappel pour savoir si le message est bien parti
def delivery_report(err, msg):
    if err is not None:
        print(f'  ❌ Échec de l\'envoi : {err}')
    else:
        print(f'  ✅ Alerte envoyée avec succès sur le topic [{msg.topic()}]')

# 2. Simulation d'une alerte vitale (JSON)
alert_vitale = {
    "patient_id": "PAT-1001",
    "timestamp": datetime.now().isoformat(),
    "heart_rate": 140,  # Tachycardie !
    "blood_pressure": "150/90",
    "alert_type": "TACHYCARDIE_SEVERE",
    "location": "Chambre 304"
}

print(f"\n🚨 GÉNÉRATION D'UNE ALERTE VITALE :")
print(json.dumps(alert_vitale, indent=2))

# 3. Envoi du message dans le topic 'vital_alerts'
print("\n📤 Envoi vers Kafka...")
producer.produce(
    topic='vital_alerts', 
    key=alert_vitale["patient_id"], 
    value=json.dumps(alert_vitale), 
    callback=delivery_report
)

# On attend que Kafka confirme la réception
producer.flush()

print("\n🎉 Le système de streaming temps réel est prêt à recevoir des données !")