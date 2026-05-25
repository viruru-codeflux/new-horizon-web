"""DermAI API — Appointment Service."""
import httpx
from fastapi import HTTPException
from api.config import settings

class AppointmentService:
    def __init__(self, token: str):
        self.token = token
        # Use service key for Supabase REST API — our custom JWTs are NOT
        # Supabase Auth JWTs, so the anon key + user token would get 401.
        self.headers = {
            "apikey": settings.supabase_service_key,
            "Authorization": f"Bearer {settings.supabase_service_key}",
            "Content-Type": "application/json",
            "Prefer": "return=representation"
        }
        self.base_url = f"{settings.supabase_url}/rest/v1"

    async def _request(self, method: str, endpoint: str, **kwargs):
        url = f"{self.base_url}/{endpoint}"
        async with httpx.AsyncClient() as client:
            res = await client.request(method, url, headers=self.headers, **kwargs)
            if not res.is_success:
                try:
                    err = res.json()
                    detail = err.get("message", res.text)
                except Exception:
                    detail = res.text
                raise HTTPException(status_code=res.status_code, detail=detail)
            
            # PostgREST returns empty body for 204
            if res.status_code == 204:
                return []
            
            try:
                return res.json()
            except Exception:
                return res.text

    async def get_doctors(self, city: str = None, specialization: str = None):
        """Fetch all verified doctors, joining with profiles to get name and avatar."""
        params = {"is_verified": "eq.true", "select": "*, profiles(full_name, avatar_url)"}
        if city:
            params["city"] = f"ilike.*{city}*"
        if specialization:
            params["specialization"] = f"ilike.*{specialization}*"
            
        data = await self._request("GET", "doctors", params=params)
        
        results = []
        for d in data:
            profile = d.pop("profiles", {}) or {}
            d["full_name"] = profile.get("full_name")
            d["avatar_url"] = profile.get("avatar_url")
            results.append(d)
        return results

    async def get_doctor(self, doctor_id: str):
        params = {"id": f"eq.{doctor_id}", "select": "*, profiles(full_name, avatar_url)"}
        data = await self._request("GET", "doctors", params=params)
        if not data:
            raise HTTPException(status_code=404, detail="Doctor not found")
        
        d = data[0]
        profile = d.pop("profiles", {}) or {}
        d["full_name"] = profile.get("full_name")
        d["avatar_url"] = profile.get("avatar_url")
        return d

    async def create_appointment(self, patient_id: str, payload: dict):
        """Creates an appointment and removes the slot from doctor's available_slots."""
        doctor_id = payload.get("doctor_id")
        slot_time = payload.get("slot_time")
        
        # 1. Get current doctor availability
        doc = await self.get_doctor(doctor_id)
        slots = doc.get("available_slots", [])
        
        # We assume slot_time comes in as ISO format. In a concurrent env, we'd use a DB function.
        if slot_time not in slots:
            raise HTTPException(status_code=400, detail="Slot not available")
            
        # 2. Book appointment
        data = {
            "patient_id": patient_id,
            "doctor_id": doctor_id,
            "slot_time": slot_time,
            "notes": payload.get("notes"),
            "status": "pending"
        }
        res = await self._request("POST", "appointments", json=data)
        
        # 3. Update slots
        slots.remove(slot_time)
        await self._request("PATCH", "doctors", params={"id": f"eq.{doctor_id}"}, json={"available_slots": slots})
        
        return res[0] if res else {}

    async def get_my_appointments(self, user_id: str):
        # With service key RLS is bypassed, so filter explicitly
        params = {
            "select": "*, doctor:doctors(clinic_address, profiles(full_name)), patient:profiles(full_name)",
            "or": f"(patient_id.eq.{user_id},doctor_id.eq.{user_id})",
            "order": "slot_time.desc"
        }
        data = await self._request("GET", "appointments", params=params)
        
        # reformat
        for a in data:
            doc = a.pop("doctor", {}) or {}
            pat = a.pop("patient", {}) or {}
            
            doc_prof = doc.get("profiles", {}) or {}
            if isinstance(doc_prof, list):
                doc_prof = doc_prof[0] if doc_prof else {}
                
            a["doctor_name"] = doc_prof.get("full_name")
            a["clinic_address"] = doc.get("clinic_address")
            a["patient_name"] = pat.get("full_name")
        return data

    async def update_appointment(self, appointment_id: str, updates: dict):
        res = await self._request("PATCH", "appointments", params={"id": f"eq.{appointment_id}"}, json=updates)
        return res[0] if res else {}
