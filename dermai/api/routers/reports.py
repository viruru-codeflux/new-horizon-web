from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from api.middleware.auth import RequireUser
from api.database.crud import get_analysis
from api.database.session import get_db
import asyncio
from functools import partial

router = APIRouter(prefix="/report", tags=["reports"])

@router.get("/{analysis_id}")
async def download_report(analysis_id: str, user=Depends(RequireUser), db=Depends(get_db)):
    record = get_analysis(db, analysis_id)
    if not record:
        raise HTTPException(404, "Analysis not found")
    if record.user_id != user['id']:
        raise HTTPException(403, "Access denied")

    from api.services.report_gen import generate_pdf_report

    pdf_bytes = await generate_pdf_report(
        record.predictions_json, 
        user.get('full_name','Anonymous'),
        record.image_url
    )

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename=dermai_report_{analysis_id}.pdf"}
    )
