"""FastAPI, Swagger, dan dashboard Bank Deposito."""

from __future__ import annotations

import csv
import io
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import HTMLResponse

from .agent import BankDepositAgent
from .api_schemas import AgentRequest, AgentResponse, PredictRequest, PredictResponse
from .cleaning import BankDepositCleaner
from .dashboard import aggregate_dashboard, build_customer_detail, split_test_frame
from .model_service import ModelService
from .rag import load_retriever
from .schema import FEATURE_COLUMNS
from .storage import (
    load_chat_history,
    load_clean_customers,
    load_prediction_history,
    record_chat_log,
    record_prediction,
)

DASHBOARD = r"""
<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Cari Nasabah Deposito</title>
<style>
:root{
  --navy:#101B2A;--navy-2:#16263a;--lime:#DCF18D;--lime-soft:#DAF561;--mist:#FDFFF1;
  --ink:#17202b;--muted:#667085;--line:#dfe7ef;--card:rgba(255,255,255,.97);
  --shadow:0 22px 55px rgba(16,27,42,.13);--radius:24px;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth;max-width:100%;overflow-x:clip}
body{margin:0;max-width:100%;overflow-x:clip;font-family:Inter,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:var(--ink);background:radial-gradient(circle at 88% 0,rgba(218,245,97,.48),transparent 30rem),linear-gradient(155deg,var(--mist) 0,#f3f9dc 42%,#fff 100%);min-height:100dvh}
a{color:#31572c;font-weight:750}
button,input,select,textarea{font:inherit}
button{cursor:pointer}
:focus-visible{outline:3px solid rgba(218,245,97,.95);outline-offset:3px}
.wrap{width:min(1160px,calc(100% - 40px));max-width:100%;margin-inline:auto}
.hero{position:relative;overflow:hidden;background:linear-gradient(135deg,var(--navy) 0,#14243a 62%,#1d3a2f 130%);color:#fff;padding:28px 0 42px}
.hero:before{content:"";position:absolute;width:520px;height:520px;border:90px solid rgba(220,241,141,.10);border-radius:50%;right:-210px;top:-300px}
.hero:after{content:"";position:absolute;width:230px;height:230px;background:rgba(218,245,97,.14);border-radius:50%;left:-90px;bottom:-150px;filter:blur(2px)}
.hero .wrap{position:relative;z-index:1}
.topbar{display:flex;align-items:center;justify-content:space-between;gap:18px;margin-bottom:42px}
.brand{display:flex;align-items:center;gap:12px;font-weight:900;letter-spacing:.02em}
.brand-mark{width:42px;height:42px;border-radius:14px;background:var(--lime);color:var(--navy);display:grid;place-items:center;font-size:20px;box-shadow:0 10px 26px rgba(0,0,0,.22)}
.menu-button{display:inline-flex;align-items:center;gap:10px;border:1px solid rgba(255,255,255,.24);background:rgba(255,255,255,.09);color:#fff;border-radius:999px;padding:10px 14px;font-weight:900;backdrop-filter:blur(10px);transition:background .18s,border-color .18s,transform .18s}
.menu-button:hover{background:rgba(220,241,141,.18);border-color:rgba(220,241,141,.55);transform:translateY(-1px)}
.hamburger-icon{display:grid;gap:4px;width:20px}
.hamburger-icon i{display:block;height:2px;border-radius:999px;background:currentColor;transition:transform .18s,opacity .18s}
.menu-button[aria-expanded="true"] .hamburger-icon i:nth-child(1){transform:translateY(6px) rotate(45deg)}
.menu-button[aria-expanded="true"] .hamburger-icon i:nth-child(2){opacity:0}
.menu-button[aria-expanded="true"] .hamburger-icon i:nth-child(3){transform:translateY(-6px) rotate(-45deg)}
.menu-backdrop{position:fixed;inset:0;z-index:1100;background:rgba(16,27,42,.52);backdrop-filter:blur(3px)}
.menu-backdrop[hidden]{display:none}
.menu-drawer{position:fixed;z-index:1101;top:0;right:0;width:min(390px,calc(100vw - 24px));height:100dvh;background:#fff;color:var(--ink);box-shadow:-24px 0 70px rgba(16,27,42,.30);padding:22px;overflow-y:auto;transform:translateX(105%);transition:transform .24s ease}
.menu-drawer.is-open{transform:translateX(0)}
.menu-drawer[hidden]{display:none}
.menu-head{display:flex;align-items:flex-start;justify-content:space-between;gap:16px;margin-bottom:18px}
.menu-head h2{font-size:26px}
.menu-head p{margin:7px 0 0;color:var(--muted);line-height:1.55;font-size:14px}
.menu-close{width:42px;height:42px;flex:0 0 auto;border:1px solid var(--line);border-radius:50%;background:#f7fbeb;color:var(--navy);font-size:25px;line-height:1}
.menu-list{display:grid;gap:10px}
.menu-item{display:flex;align-items:center;gap:13px;width:100%;border:1px solid var(--line);background:#fbfef2;color:var(--ink);border-radius:18px;padding:14px;text-align:left;transition:border-color .18s,background .18s,transform .18s}
.menu-item:hover{border-color:#b8d978;background:#f1f9dc;transform:translateY(-1px)}
.menu-item-icon{width:42px;height:42px;flex:0 0 auto;border-radius:14px;background:var(--navy);color:var(--lime);display:grid;place-items:center;font-weight:950}
.menu-item b{display:block;color:var(--navy);line-height:1.35}
.menu-item>span:last-child{display:block;color:var(--muted);font-size:13px;line-height:1.5;margin-top:3px}
.menu-note{margin-top:16px;background:#f8fafc;border:1px solid var(--line);border-radius:16px;padding:13px 14px;color:#344054;font-size:13.5px;line-height:1.6}
.badge{display:inline-flex;align-items:center;gap:8px;background:rgba(220,241,141,.16);border:1px solid rgba(220,241,141,.42);color:var(--lime);font-weight:850;border-radius:999px;padding:7px 12px;font-size:13px}
.badge i{width:8px;height:8px;border-radius:50%;background:var(--lime-soft);box-shadow:0 0 0 5px rgba(218,245,97,.14)}
h1{margin:18px 0 12px;font-size:clamp(38px,6vw,68px);line-height:.98;letter-spacing:-.045em;max-width:820px}
.hero-copy{max-width:780px;color:#dbe7f3;line-height:1.7;font-size:clamp(16px,2vw,19px);margin:0}
.workflow{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin-top:34px}
.workflow a,.workflow button{display:block;width:100%;text-align:left;text-decoration:none;background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.14);border-radius:20px;padding:18px;color:#fff;backdrop-filter:blur(10px)}
.workflow a:hover,.workflow button:hover{background:rgba(220,241,141,.14);border-color:rgba(220,241,141,.42)}
.workflow strong{display:flex;align-items:center;gap:10px;font-size:17px;line-height:1.3}
.workflow strong i{width:30px;height:30px;flex:0 0 auto;border-radius:10px;background:var(--lime);color:var(--navy);display:grid;place-items:center;font-style:normal;font-size:14px}
.workflow span{display:block;margin-top:9px;color:#c9d8e8;font-size:13.5px;line-height:1.55}
main{padding:30px 0 110px}
.dashboard-card{margin-bottom:20px}
.dashboard-head{display:flex;justify-content:space-between;align-items:flex-start;gap:18px;flex-wrap:wrap}
.dashboard-source{color:var(--muted);font-size:14px;line-height:1.6;margin:8px 0 0;overflow-wrap:anywhere}
.dashboard-actions{display:flex;gap:10px;flex-wrap:wrap}
.dashboard-actions button{border:1px solid #d7e5b8;background:#f7fbeb;color:#38520f;border-radius:999px;padding:10px 14px;font-weight:850}
.dashboard-actions button:hover{background:var(--lime)}
.dashboard-actions button[hidden]{display:none}
.dashboard-metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-top:20px}
.dashboard-metric{min-width:0;background:#fbfef2;border:1px solid var(--line);border-radius:18px;padding:16px}
.dashboard-metric strong{display:block;color:var(--navy);font-size:clamp(25px,4vw,36px);line-height:1.05;letter-spacing:-.03em}
.dashboard-metric span{display:block;color:var(--muted);font-size:13px;line-height:1.45;margin-top:6px}
.dashboard-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px;margin-top:22px}
.dashboard-panel{min-width:0;border-top:1px solid var(--line);padding-top:16px}
.dashboard-panel h3{margin:0 0 12px}
.bar-list{display:grid;gap:11px}
.bar-row{min-width:0}
.bar-label{display:flex;justify-content:space-between;gap:12px;font-size:13px;line-height:1.45}
.bar-label span{min-width:0;overflow-wrap:anywhere;color:#344054}
.bar-label b{flex:0 0 auto;color:var(--navy);text-align:right}
.bar-track{height:9px;background:#e8eef4;border-radius:999px;overflow:hidden;margin-top:5px}
.bar-fill{height:100%;min-width:0;background:linear-gradient(90deg,#8db63f,var(--lime-soft));border-radius:inherit}
.bar-note{color:var(--muted);font-size:12px;line-height:1.45;margin-top:4px}
.dashboard-empty{color:var(--muted);line-height:1.65;margin-top:18px}
.history-card{margin-bottom:20px;transition:border-color .18s,box-shadow .18s}
.history-card:hover{border-color:#cfe3a8;box-shadow:0 24px 58px rgba(16,27,42,.15)}
.history-toggle{display:flex;align-items:center;justify-content:space-between;gap:18px;width:100%;border:0;background:transparent;color:var(--navy);padding:2px 0;text-align:left;border-radius:18px}
.history-toggle h2{font-size:clamp(22px,3vw,30px)}
.collapse-action{display:inline-flex;align-items:center;gap:10px;flex:0 0 auto;border:1px solid #cfe3a8;background:linear-gradient(145deg,#f7fbeb,#eef7d8);color:#38520f;border-radius:999px;padding:8px 9px 8px 14px;font-size:13px;font-weight:950;box-shadow:0 8px 20px rgba(82,117,28,.12);transition:background .18s,transform .18s,box-shadow .18s}
.history-toggle:hover .collapse-action{background:var(--lime);transform:translateY(-1px);box-shadow:0 12px 24px rgba(82,117,28,.18)}
.collapse-action .detail-chevron{width:34px;height:34px;flex:0 0 auto;border-radius:50%;background:var(--navy);color:var(--lime);display:grid;place-items:center;box-shadow:inset 0 0 0 1px rgba(255,255,255,.14)}
.collapse-action svg{width:19px;height:19px;fill:none;stroke:currentColor;stroke-width:2.6;stroke-linecap:round;stroke-linejoin:round;transition:transform .2s ease}
.history-toggle[aria-expanded="true"] .collapse-action{background:var(--navy);color:#fff;border-color:var(--navy)}
.history-toggle[aria-expanded="true"] .collapse-action .detail-chevron{background:var(--lime);color:var(--navy)}
.history-toggle[aria-expanded="true"] .collapse-action svg{transform:rotate(180deg)}
.collapse-label-open{display:none}
.history-toggle[aria-expanded="true"] .collapse-label-closed{display:none}
.history-toggle[aria-expanded="true"] .collapse-label-open{display:inline}
.history-content{margin-top:18px}
.history-content[hidden]{display:none}
.history-list{display:grid;gap:10px}
.history-item{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr) minmax(0,.8fr) minmax(0,.9fr);gap:14px;align-items:center;background:#fbfef2;border:1px solid var(--line);border-radius:16px;padding:13px 15px}
.history-item span{display:block;color:var(--muted);font-size:12px;line-height:1.45}
.history-item b{display:block;color:var(--navy);line-height:1.45;overflow-wrap:anywhere}
.history-score{text-align:right}
.chat-history-list{display:grid;gap:12px}
.chat-history-item{background:#fbfef2;border:1px solid var(--line);border-radius:18px;padding:16px}
.chat-history-head{display:flex;align-items:flex-start;justify-content:space-between;gap:14px;flex-wrap:wrap;margin-bottom:12px}
.chat-history-head span{display:block;color:var(--muted);font-size:12px;line-height:1.45}
.chat-history-head b{display:block;color:var(--navy);line-height:1.45;overflow-wrap:anywhere}
.chat-decision{flex:0 0 auto;background:#eef7d8;color:#40551f;border-radius:999px;padding:7px 11px;font-size:12.5px;font-weight:900;text-align:center}
.chat-decision.is-held{background:#fff3d6;color:#7a4b00}
.chat-history-text{display:grid;gap:10px}
.chat-history-text div{background:#fff;border:1px solid var(--line);border-radius:14px;padding:12px 13px}
.chat-history-text span{display:block;color:var(--muted);font-size:12px;font-weight:850;margin-bottom:5px}
.chat-history-text p{margin:0;line-height:1.62;white-space:pre-wrap;overflow-wrap:anywhere}
.chat-history-meta{display:flex;gap:8px;flex-wrap:wrap;margin-top:12px}
.chat-history-meta span{background:#f2f6fa;border:1px solid var(--line);border-radius:999px;padding:7px 10px;font-size:12.5px;font-weight:760;color:#344054}
.chat-history-sources{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}
.chat-history-sources a{background:#f7fbeb;border:1px solid #dcebba;border-radius:999px;padding:7px 10px;font-size:12.5px;text-decoration:none}
.customer-tools{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:12px;align-items:center;margin-bottom:14px}
.customer-tabs{display:flex;gap:8px;flex-wrap:wrap}
.customer-tab{border:1px solid #d7e5b8;background:#f7fbeb;color:#38520f;border-radius:999px;padding:10px 13px;font-weight:900}
.customer-tab:hover{background:#eef7d8}
.customer-tab[aria-selected="true"]{background:var(--navy);border-color:var(--navy);color:var(--lime)}
.customer-search{min-width:min(320px,100%)}
.customer-summary{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}
.customer-summary span{background:#f2f6fa;border:1px solid var(--line);border-radius:999px;padding:7px 10px;font-size:12.5px;font-weight:760;color:#344054}
.customer-list{display:grid;gap:10px}
.customer-item{display:grid;grid-template-columns:auto minmax(0,1fr) auto;gap:14px;align-items:center;width:100%;border:1px solid var(--line);background:#fbfef2;color:var(--ink);border-radius:18px;padding:14px;text-align:left;transition:border-color .18s,background .18s,transform .18s}
.customer-item:hover{border-color:#b8d978;background:#f7fbeb;transform:translateY(-1px)}
.customer-rank{min-width:44px;height:44px;padding:0 8px;border-radius:15px;background:var(--navy);color:var(--lime);display:grid;place-items:center;font-weight:950}
.customer-item.is-not-priority .customer-rank{background:#eef2f6;color:#526273}
.customer-main{min-width:0}
.customer-main b{display:block;color:var(--navy);overflow-wrap:anywhere}
.customer-main span{display:block;color:var(--muted);font-size:13px;line-height:1.5;margin-top:3px;overflow-wrap:anywhere}
.customer-score{text-align:right;flex:0 0 auto}
.customer-score strong{display:block;color:var(--navy);font-size:21px;line-height:1.1}
.customer-score span{display:block;color:#52751c;font-size:12px;font-weight:900;margin-top:4px}
.customer-item.is-not-priority .customer-score span{color:#667085}
.customer-more{margin-top:14px;border:1px solid #d7e5b8;background:#f7fbeb;color:#38520f;border-radius:999px;padding:11px 16px;font-weight:900}
.customer-more:hover{background:var(--lime)}
.customer-more[hidden]{display:none}
.customer-modal-backdrop{position:fixed;inset:0;z-index:1200;background:rgba(16,27,42,.58);backdrop-filter:blur(4px);display:grid;place-items:center;padding:18px}
.customer-modal-backdrop[hidden]{display:none}
.customer-modal{width:min(760px,100%);max-height:min(88dvh,900px);overflow-y:auto;background:#fff;border-radius:26px;box-shadow:0 34px 90px rgba(16,27,42,.36);padding:24px}
.customer-modal-head{display:flex;align-items:flex-start;justify-content:space-between;gap:16px}
.customer-modal-head h2{font-size:clamp(25px,4vw,36px);overflow-wrap:anywhere}
.customer-modal-close{width:44px;height:44px;flex:0 0 auto;border:1px solid var(--line);border-radius:50%;background:#f7fbeb;color:var(--navy);font-size:26px;line-height:1}
.customer-detail-score{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin:18px 0}
.customer-detail-score div{background:#fbfef2;border:1px solid var(--line);border-radius:16px;padding:13px}
.customer-detail-score span{display:block;color:var(--muted);font-size:12px;line-height:1.45}
.customer-detail-score b{display:block;color:var(--navy);font-size:19px;line-height:1.3;margin-top:4px;overflow-wrap:anywhere}
.customer-recommendation{background:#eef7d8;border:1px solid #d7e5b8;border-radius:18px;padding:15px 16px;line-height:1.65;color:#2f4712}
.customer-recommendation.is-not-priority{background:#f2f6fa;border-color:var(--line);color:#344054}
.customer-notes{display:flex;gap:8px;flex-wrap:wrap;margin-top:12px}
.customer-notes span{background:#fff;border:1px solid #d7e5b8;border-radius:999px;padding:7px 10px;font-size:12.5px;font-weight:760}
.customer-detail-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-top:16px}
.customer-detail-grid div{background:#fbfcfe;border:1px solid var(--line);border-radius:15px;padding:12px 13px}
.customer-detail-grid span{display:block;color:var(--muted);font-size:12px;line-height:1.45}
.customer-detail-grid b{display:block;color:var(--navy);line-height:1.5;margin-top:4px;overflow-wrap:anywhere}
.layout{display:grid;grid-template-columns:minmax(0,1.18fr) minmax(0,.82fr);gap:20px;align-items:start}
.stack{display:grid;gap:20px;min-width:0}
.card{min-width:0;background:var(--card);border:1px solid rgba(217,226,236,.92);border-radius:var(--radius);padding:26px;box-shadow:var(--shadow)}
.card-head{display:flex;justify-content:space-between;gap:18px;align-items:flex-start;margin-bottom:8px}
.eyebrow{font-size:12px;font-weight:900;letter-spacing:.13em;text-transform:uppercase;color:#5b7a24;margin-bottom:7px}
h2{margin:0;color:var(--navy);font-size:clamp(24px,3vw,32px);letter-spacing:-.025em}
h3{margin:24px 0 4px;color:var(--navy);font-size:16px}
.small{color:var(--muted);font-size:14px;line-height:1.65}
.card-head .small{margin:8px 0 0;max-width:620px}
.pill{flex:0 0 auto;background:#f1f8d7;color:#38520f;border:1px solid #d9eda5;border-radius:999px;padding:7px 11px;font-size:12px;font-weight:850}
.form-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:13px 14px}
.field{min-width:0}
label{display:block;font-size:13px;font-weight:780;margin:10px 0 6px;color:#344054}
.field-note{color:var(--muted);font-size:12px;line-height:1.45;margin-top:5px}
input,select,textarea{width:100%;min-width:0;max-width:100%;border:1px solid #cbd5e1;border-radius:14px;padding:12px 13px;background:#fff;color:var(--ink);transition:border-color .18s,box-shadow .18s}
input:hover,select:hover,textarea:hover{border-color:#aebdd0}
input:focus,select:focus,textarea:focus{outline:none;border-color:#8db63f;box-shadow:0 0 0 4px rgba(218,245,97,.34)}
.primary,.secondary,.download-button{border:0;border-radius:999px;font-weight:900;padding:14px 20px;transition:transform .18s,box-shadow .18s,opacity .18s}
.primary{background:var(--navy);color:#fff;box-shadow:0 12px 26px rgba(16,27,42,.22)}
.secondary{background:var(--lime);color:var(--navy);box-shadow:0 12px 26px rgba(141,182,63,.20)}
.download-button{background:var(--navy);color:#fff;margin-top:16px}
.primary:hover,.secondary:hover,.download-button:hover{transform:translateY(-1px)}
button:disabled{opacity:.55;cursor:wait;transform:none}
.form-actions{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-top:22px}
.economy{margin-top:24px;border:1px solid var(--line);border-radius:18px;background:#fbfef2;padding:4px 16px 16px}
.economy summary{cursor:pointer;font-weight:900;color:var(--navy);padding:14px 0 4px}
.economy .small{margin:6px 0 4px}
.result{margin-top:20px;background:linear-gradient(145deg,#fbfef2,#f8fafc);border:1px solid var(--line);border-radius:20px;padding:20px;line-height:1.65;min-height:92px}
.result-empty{color:var(--muted)}
.prob-row{display:flex;align-items:end;justify-content:space-between;gap:18px;flex-wrap:wrap}
.big{font-size:clamp(44px,7vw,64px);font-weight:950;letter-spacing:-.05em;line-height:.95;color:var(--navy)}
.label-chip{background:var(--lime);color:var(--navy);border-radius:999px;padding:8px 12px;font-weight:900;font-size:13px}
.meter{height:12px;background:#e8eef4;border-radius:999px;overflow:hidden;margin:18px 0 12px}
.meter-fill{height:100%;width:0;background:linear-gradient(90deg,#9ccf3d,var(--lime-soft));border-radius:inherit;transition:width .55s ease}
.result-meta{color:#344054;font-size:14.5px;line-height:1.65}
.csv-help{margin-top:16px;background:#f8fafc;border:1px solid var(--line);border-radius:16px;padding:14px 16px;color:#344054;font-size:14px;line-height:1.65}
.csv-help summary{cursor:pointer;font-weight:850;color:var(--navy)}
.csv-help code{overflow-wrap:anywhere;background:#eef4e4;border-radius:6px;padding:1px 5px}
.template-link{display:inline-flex;margin-top:14px;text-decoration:none;background:var(--navy);color:#fff;border-radius:999px;padding:11px 16px;font-weight:900}
.upload-box{border:1.5px dashed #b9c9a6;background:#fcfff4;border-radius:20px;padding:18px;margin-top:16px}
.upload-box input{background:#fff}
.summary-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-bottom:16px}
.summary-item{background:#fff;border:1px solid var(--line);border-radius:16px;padding:13px}
.summary-item strong{display:block;font-size:24px;color:var(--navy);line-height:1.1}
.summary-item span{display:block;color:var(--muted);font-size:12.5px;line-height:1.45;margin-top:4px}
.priority-list{display:grid;gap:9px;margin-top:14px}
.priority-item{display:flex;align-items:center;justify-content:space-between;gap:14px;width:100%;background:#fff;border:1px solid var(--line);border-radius:16px;padding:12px 14px;color:var(--ink);text-align:left}
.priority-item:hover{border-color:#b8d978;background:#f7fbeb}
.priority-item b{color:var(--navy);overflow-wrap:anywhere}
.priority-item small{display:block;color:var(--muted);margin-top:2px}
.priority-score{text-align:right;flex:0 0 auto}
.priority-score strong{display:block;color:var(--navy);font-size:19px}
.priority-score span{font-size:12px;font-weight:850;color:#52751c}
.notice{background:#fff8e6;border:1px solid #f0d48a;border-radius:15px;padding:12px 14px;color:#6b4e00;font-size:13.5px;line-height:1.6;margin-top:14px}
.feature-list{display:grid;gap:14px;margin-top:18px}
.feature{display:flex;gap:13px;align-items:flex-start}
.feature-icon{width:38px;height:38px;flex:0 0 auto;border-radius:13px;background:var(--navy);color:var(--lime);display:grid;place-items:center;font-weight:950}
.feature b{display:block;color:var(--navy);margin-bottom:3px}
.feature span{color:var(--muted);font-size:14px;line-height:1.55}
.source-tags{display:flex;gap:8px;flex-wrap:wrap;margin-top:16px}
.source-tags span{background:#f2f6fa;border:1px solid var(--line);border-radius:999px;padding:7px 10px;font-size:13px;font-weight:760;color:#344054}
footer{color:var(--muted);font-size:14px;line-height:1.7;margin-top:26px;padding:0 4px}
.chat-launcher{position:fixed;right:24px;bottom:24px;z-index:1000;width:64px;height:64px;border:0;border-radius:50%;background:var(--navy);color:var(--lime);display:grid;place-items:center;box-shadow:0 18px 42px rgba(16,27,42,.34),0 0 0 6px rgba(220,241,141,.30);transition:transform .2s,background .2s}
.chat-launcher:hover{transform:translateY(-2px) scale(1.02)}
.chat-launcher svg{width:29px;height:29px;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
.chat-launcher .icon-close{display:none}
.chat-launcher[aria-expanded="true"]{background:var(--lime);color:var(--navy)}
.chat-launcher[aria-expanded="true"] .icon-chat{display:none}
.chat-launcher[aria-expanded="true"] .icon-close{display:block}
.chat-launcher .launcher-dot{position:absolute;top:3px;right:3px;width:14px;height:14px;border-radius:50%;background:#7ac74f;border:3px solid #fff}
.chat-panel{position:fixed;right:24px;bottom:102px;z-index:999;width:min(430px,calc(100vw - 32px));height:min(690px,calc(100dvh - 126px));background:#fff;border:1px solid rgba(203,213,225,.95);border-radius:28px;box-shadow:0 30px 80px rgba(16,27,42,.30);display:flex;flex-direction:column;overflow:hidden;transform-origin:bottom right;transition:opacity .22s ease,transform .22s ease}
.chat-panel[hidden]{display:none}
.chat-panel.is-closing{opacity:0;transform:translateY(14px) scale(.97);pointer-events:none}
.chat-header{background:linear-gradient(135deg,var(--navy),#1c344d);color:#fff;padding:18px 18px 16px;display:flex;align-items:center;gap:13px}
.agent-avatar{width:46px;height:46px;border-radius:16px;background:var(--lime);color:var(--navy);display:grid;place-items:center;font-weight:950;font-size:20px;flex:0 0 auto}
.chat-title{min-width:0;flex:1}
.chat-title strong{display:block;font-size:17px;line-height:1.2}
.chat-title span{display:flex;align-items:center;gap:7px;color:#c9d8e8;font-size:12.5px;line-height:1.4;margin-top:4px}
.online-dot{width:8px;height:8px;border-radius:50%;background:#8ee06b;flex:0 0 auto}
.chat-close{width:40px;height:40px;border:1px solid rgba(255,255,255,.22);border-radius:50%;background:rgba(255,255,255,.07);color:#fff;display:grid;place-items:center;font-size:24px;line-height:1}
.chat-close:hover{background:rgba(255,255,255,.16)}
.chat-messages{flex:1;overflow-y:auto;padding:18px;background:linear-gradient(180deg,#fbfef2,#f7fafc);scroll-behavior:smooth}
.message-row{display:flex;margin:0 0 14px}
.message-row.user{justify-content:flex-end}
.bubble{max-width:88%;padding:13px 15px;border-radius:20px;line-height:1.62;font-size:14.5px;overflow-wrap:anywhere;box-shadow:0 8px 22px rgba(16,27,42,.06)}
.message-row.agent .bubble{background:#fff;border:1px solid var(--line);border-bottom-left-radius:7px;color:var(--ink)}
.message-row.user .bubble{background:var(--navy);color:#fff;border-bottom-right-radius:7px}
.bubble p{margin:0;white-space:pre-wrap}
.sources{display:grid;gap:9px;margin-top:12px}
.confidence-note{display:inline-flex;margin-top:10px;padding:5px 9px;border-radius:999px;background:#eef7d8;color:#40551f;font-size:12px;font-weight:700}
.detail-chevron{flex:0 0 auto;transition:transform .18s ease;display:grid;place-items:center}
.detail-chevron svg{width:19px;height:19px;fill:none;stroke:currentColor;stroke-width:2.6;stroke-linecap:round;stroke-linejoin:round}
.source-card{display:block;text-decoration:none;background:#f7fbeb;border:1px solid #dcebba;border-radius:15px;padding:11px 12px;color:var(--ink)}
.source-card:hover{border-color:#b8d978;background:#f1f9dc}
.source-card b{display:block;color:var(--navy);font-size:13px;line-height:1.4}
.source-card span{display:block;color:var(--muted);font-size:12.5px;line-height:1.5;margin-top:3px}
.typing{display:inline-flex;gap:5px;align-items:center;padding:4px 2px}
.typing i{width:7px;height:7px;border-radius:50%;background:#8a9aad;animation:typing 1.1s infinite ease-in-out}
.typing i:nth-child(2){animation-delay:.15s}.typing i:nth-child(3){animation-delay:.3s}
@keyframes typing{0%,60%,100%{transform:translateY(0);opacity:.45}30%{transform:translateY(-4px);opacity:1}}
.quick-prompts{display:flex;gap:8px;flex-wrap:wrap;padding:12px 14px 0;background:#fff}
.quick-prompts button{border:1px solid #d7e5b8;background:#f7fbeb;color:#38520f;border-radius:999px;padding:8px 11px;font-size:12.5px;font-weight:800;text-align:left}
.quick-prompts button:hover{background:var(--lime)}
.chat-form{display:flex;gap:10px;align-items:flex-end;padding:12px 14px calc(14px + env(safe-area-inset-bottom));background:#fff}
.chat-form textarea{min-height:52px;max-height:120px;resize:none;border-radius:18px;padding:13px 14px;line-height:1.45}
.send-button{width:50px;height:50px;flex:0 0 auto;border:0;border-radius:50%;background:var(--navy);color:var(--lime);display:grid;place-items:center;box-shadow:0 10px 24px rgba(16,27,42,.24)}
.send-button svg{width:21px;height:21px;fill:none;stroke:currentColor;stroke-width:2.2;stroke-linecap:round;stroke-linejoin:round}
.chat-hint{padding:0 16px 12px;background:#fff;color:#98a2b3;font-size:11.5px;line-height:1.45}

.page-section[hidden]{display:none}
.menu-item{text-decoration:none}
.menu-item.is-active{border-color:#8db63f;background:#eef7d8}
.dashboard-actions a{border:1px solid #d7e5b8;background:#f7fbeb;color:#38520f;border-radius:999px;padding:10px 14px;font-weight:850;text-decoration:none}
.dashboard-actions a:hover{background:var(--lime)}
.kpi-filters{display:grid;grid-template-columns:repeat(4,minmax(0,1fr)) auto;gap:10px;align-items:end;margin-top:20px;background:#f8fafc;border:1px solid var(--line);border-radius:18px;padding:14px}
.kpi-filters label{margin:0 0 6px}
.kpi-filters select{background:#fff}
.filter-reset{border:1px solid #d7e5b8;background:#fff;color:#38520f;border-radius:999px;padding:12px 16px;font-weight:900;white-space:nowrap}
.filter-reset:hover{background:var(--lime)}
.dashboard-metric{display:block;text-decoration:none;color:inherit}
a.dashboard-metric:hover,button.dashboard-metric:hover{border-color:#b8d978;background:#f1f9dc;transform:translateY(-1px)}
button.dashboard-metric{width:100%;text-align:left;font:inherit}
.dashboard-metric small{display:block;color:#52751c;font-size:12px;font-weight:850;line-height:1.45;margin-top:8px}
.dashboard-grid{grid-template-columns:repeat(2,minmax(0,1fr))}
.dashboard-panel{background:#fff;border:1px solid var(--line);border-radius:18px;padding:16px}
.dashboard-panel h3{margin-top:0}
.bar-button{display:block;width:100%;border:0;background:transparent;color:inherit;padding:0;text-align:left;border-radius:10px}
.bar-button:hover .bar-label span{color:var(--navy);font-weight:850}
.bar-button:hover .bar-track{outline:2px solid rgba(141,182,63,.28)}
.top-customers{display:grid;gap:9px}
.top-customer{display:grid;grid-template-columns:auto minmax(0,1fr) auto;gap:12px;align-items:center;width:100%;border:1px solid var(--line);background:#fbfef2;border-radius:15px;padding:11px 12px;color:var(--ink);text-align:left;text-decoration:none}
.top-customer:hover{border-color:#b8d978;background:#f7fbeb}
.top-customer .customer-rank{display:grid}
.top-customer b{display:block;color:var(--navy);overflow-wrap:anywhere}
.top-customer span{display:block;color:var(--muted);font-size:12.5px;line-height:1.45;margin-top:2px;overflow-wrap:anywhere}
.top-customer strong{color:var(--navy);font-size:19px}
.page-head{margin-bottom:18px}
.page-head .dashboard-source{max-width:820px}
.active-data-note{display:flex;justify-content:space-between;align-items:center;gap:14px;flex-wrap:wrap;background:#eef7d8;border:1px solid #d7e5b8;border-radius:18px;padding:14px 16px;color:#2f4712;line-height:1.55;margin-top:16px}
.active-data-note a{background:var(--navy);color:#fff;text-decoration:none;border-radius:999px;padding:10px 15px;font-weight:900}
body[data-route="dashboard"] .hero{padding-bottom:42px}
body:not([data-route="dashboard"]) .hero{padding-bottom:30px}
body:not([data-route="dashboard"]) h1{font-size:clamp(34px,5vw,54px)}
body:not([data-route="dashboard"]) .workflow{display:none}

.column-chart{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;align-items:end;min-height:230px;padding-top:8px}
.column-item{display:grid;grid-template-rows:auto 150px auto;gap:8px;align-items:end;border:0;background:transparent;color:inherit;padding:6px 2px;border-radius:12px;text-align:center;font:inherit}
.column-item:hover,.column-item.is-selected{background:#f1f9dc}
.column-value{font-size:12px;font-weight:900;color:var(--navy);line-height:1.35}
.column-track{height:150px;display:flex;align-items:flex-end;justify-content:center;border-bottom:2px solid #dbe4ee}
.column-fill{width:min(54px,82%);min-height:4px;border-radius:10px 10px 3px 3px;background:linear-gradient(180deg,#b8d978,#7da83a)}
.column-label{font-size:11.5px;line-height:1.35;color:var(--muted);font-weight:750}
.donut-wrap{display:grid;grid-template-columns:170px minmax(0,1fr);gap:18px;align-items:center;min-height:230px}
.donut{position:relative;width:170px;height:170px;border-radius:50%;display:grid;place-items:center}
.donut::after{content:"";position:absolute;inset:24px;background:#fff;border-radius:50%}
.donut-center{position:relative;z-index:1;text-align:center;color:var(--navy)}
.donut-center strong{display:block;font-size:30px;line-height:1}
.donut-center span{display:block;font-size:11.5px;font-weight:800;color:var(--muted);margin-top:5px}
.donut-legend{display:grid;gap:10px}
.donut-legend a{display:grid;grid-template-columns:auto minmax(0,1fr) auto;gap:10px;align-items:center;border:1px solid var(--line);border-radius:14px;padding:11px 12px;color:var(--ink);text-decoration:none;background:#fbfef2}
.donut-legend a:hover{border-color:#b8d978;background:#f7fbeb}
.legend-dot{width:13px;height:13px;border-radius:50%}
.legend-dot.priority{background:#7da83a}
.legend-dot.not-priority{background:#dbe4ee}
.donut-legend b{color:var(--navy)}
.donut-legend span{display:block;color:var(--muted);font-size:12px;margin-top:2px}
.chart-note{color:var(--muted);font-size:12.5px;line-height:1.5;margin:12px 0 0}
@media(max-width:1024px){
  .layout{grid-template-columns:minmax(0,1fr)}
  .workflow{grid-template-columns:minmax(0,1fr)}
  .dashboard-metrics{grid-template-columns:repeat(2,minmax(0,1fr))}
  .dashboard-grid{grid-template-columns:minmax(0,1fr)}
  .kpi-filters{grid-template-columns:repeat(2,minmax(0,1fr))}
  .history-item{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}
  .history-score{text-align:left}
}
@media(max-width:760px){
  .wrap{width:calc(100% - 28px)}
  .hero{padding:20px 0 32px}
  .topbar{margin-bottom:30px;align-items:flex-start}
  main{padding-top:20px}
  .card{padding:21px;border-radius:22px}
  .form-grid{grid-template-columns:minmax(0,1fr)}
  .primary,.secondary,.download-button{width:100%}
  .form-actions .small{width:100%}
  .chat-launcher{right:16px;bottom:calc(16px + env(safe-area-inset-bottom));width:60px;height:60px}
  .chat-panel{left:10px;right:10px;bottom:calc(88px + env(safe-area-inset-bottom));width:auto;height:min(720px,calc(100dvh - 104px));border-radius:24px}
  .bubble{max-width:92%}
  .menu-button span:last-child{display:none}
  .menu-button{padding:11px 13px}
  .collapse-action{padding:7px}
  .collapse-label-closed,.collapse-label-open{display:none!important}
  .customer-tools{grid-template-columns:minmax(0,1fr)}
  .kpi-filters{grid-template-columns:minmax(0,1fr)}
  .filter-reset{width:100%}
  .top-customer{grid-template-columns:auto minmax(0,1fr)}
  .top-customer strong{grid-column:2}
  .donut-wrap{grid-template-columns:minmax(0,1fr);justify-items:center}
  .donut-legend{width:100%}
  .column-chart{gap:5px}
  .column-label{font-size:10.5px}
  .customer-item{grid-template-columns:auto minmax(0,1fr)}
  .customer-score{grid-column:2;text-align:left;display:flex;align-items:baseline;gap:8px}
  .customer-detail-score{grid-template-columns:minmax(0,1fr)}
  .customer-detail-grid{grid-template-columns:minmax(0,1fr)}
  .customer-modal{padding:20px;border-radius:22px}
}
@media(prefers-reduced-motion:reduce){
  *,*:before,*:after{scroll-behavior:auto!important;transition:none!important;animation:none!important}
}
</style>
</head>
<body data-route="dashboard">
<header class="hero">
  <div class="wrap">
    <div class="topbar">
      <div class="brand"><span class="brand-mark">D</span><span>Layanan Deposito</span></div>
      <button id="menuButton" class="menu-button" type="button" aria-label="Buka menu utama" aria-expanded="false" aria-controls="mainMenu">
        <span class="hamburger-icon" aria-hidden="true"><i></i><i></i><i></i></span>
        <span>Menu</span>
      </button>
    </div>
    <span class="badge"><i></i> <span id="heroBadge">Untuk administrator bank</span></span>
    <h1 id="heroTitle">Cari nasabah berpotensi deposito</h1>
    <p class="hero-copy" id="heroCopy">Dasbor ini mengikuti data aktif. Mulailah dengan data contoh, kemudian unggah berkas CSV untuk memperbarui indikator kinerja, grafik, dan daftar nasabah dengan data terbaru.</p>
    <section class="workflow" aria-label="Langkah kerja administrator">
      <a href="./" data-route-link="dashboard"><strong><i>1</i> Lihat indikator nasabah</strong><span>Lihat jumlah nasabah, kelompok prioritas, rata-rata peluang, dan sebaran nasabah.</span></a>
      <a href="#saring-csv" data-dashboard-anchor><strong><i>2</i> Ubah data dengan berkas CSV</strong><span>Unggah daftar terbaru agar dasbor berubah mengikuti berkas tersebut.</span></a>
      <button id="openAssistantCard" type="button"><strong><i>3</i> Tanyakan syarat deposito</strong><span>Buka Asisten Deposito untuk menanyakan syarat, denda pencairan, pajak, dan penjaminan.</span></button>
    </section>
  </div>
</header>

<div id="menuBackdrop" class="menu-backdrop" hidden></div>
<aside id="mainMenu" class="menu-drawer" aria-labelledby="mainMenuTitle" aria-hidden="true" hidden>
  <div class="menu-head">
    <div>
      <div class="eyebrow">Menu utama</div>
      <h2 id="mainMenuTitle">Pilih halaman</h2>
      <p>Pilih halaman yang ingin dibuka. Dasbor dan daftar nasabah mengikuti data contoh atau berkas CSV aktif terakhir.</p>
    </div>
    <button id="menuClose" class="menu-close" type="button" aria-label="Tutup menu utama">×</button>
  </div>
  <nav class="menu-list" aria-label="Menu dasbor">
    <a class="menu-item" href="./" data-route-link="dashboard">
      <span class="menu-item-icon">1</span>
      <span><b>Dasbor indikator kinerja</b><span>Jumlah nasabah, kelompok prioritas, rata-rata peluang, dan grafik data aktif.</span></span>
    </a>
    <a class="menu-item" href="nasabah?status=prioritas" data-route-link="nasabah">
      <span class="menu-item-icon">2</span>
      <span><b>Daftar nasabah</b><span>Pilih Semua, Prioritas untuk dihubungi, atau Belum menjadi prioritas pada halaman nasabah.</span></span>
    </a>
    <a class="menu-item" href="#saring-csv" data-dashboard-anchor>
      <span class="menu-item-icon">3</span>
      <span><b>Penyaringan daftar CSV</b><span>Bagian unggahan tetap berada pada dasbor, di bawah grafik, untuk mengubah data aktif.</span></span>
    </a>
    <a class="menu-item" href="riwayat-pemeriksaan" data-route-link="riwayat-pemeriksaan">
      <span class="menu-item-icon">4</span>
      <span><b>Riwayat pemeriksaan</b><span>Catatan hasil prediksi dari formulir lama, asisten, dan berkas CSV.</span></span>
    </a>
    <a class="menu-item" href="riwayat-percakapan" data-route-link="riwayat-percakapan">
      <span class="menu-item-icon">5</span>
      <span><b>Riwayat percakapan asisten</b><span>Pertanyaan, jawaban, keyakinan, keputusan, dan sumber resmi.</span></span>
    </a>
  </nav>
  <div class="menu-note">Pilih kartu nasabah untuk melihat rincian profil, peluang, status prioritas, dan saran tindak lanjut.</div>
</aside>

<main>
  <div class="wrap">
    <section class="card dashboard-card page-section" id="ringkasan-nasabah" data-page="dashboard" aria-labelledby="dashboardTitle">
      <div class="dashboard-head">
        <div>
          <div class="eyebrow">Dasbor indikator kinerja</div>
          <h2 id="dashboardTitle">Kinerja pencarian nasabah</h2>
          <p id="dashboardSource" class="dashboard-source">Sumber data: data contoh untuk dasbor</p>
        </div>
        <div class="dashboard-actions">
          <a href="#saring-csv" data-dashboard-anchor>Ubah data CSV</a>
          <button id="backToExampleDashboard" type="button" hidden>Kembali ke data contoh</button>
        </div>
      </div>
      <div class="kpi-filters" aria-label="Penyaring dasbor">
        <div><label for="filterJob">Pekerjaan</label><select id="filterJob"><option value="">Semua pekerjaan</option></select></div>
        <div><label for="filterPrevious">Penawaran sebelumnya</label><select id="filterPrevious"><option value="">Semua hasil</option></select></div>
        <div><label for="filterMarital">Status perkawinan</label><select id="filterMarital"><option value="">Semua status</option></select></div>
        <div><label for="filterBand">Kelompok peluang</label><select id="filterBand"><option value="">Semua peluang</option><option value="0-0.05">Di bawah 5%</option><option value="0.05-0.10">5% sampai di bawah 10%</option><option value="0.10-0.20">10% sampai di bawah 20%</option><option value="0.20-0.40">20% sampai di bawah 40%</option><option value="0.40-1.01">40% ke atas</option></select></div>
        <button id="resetDashboardFilters" class="filter-reset" type="button">Atur ulang penyaring</button>
      </div>
      <div id="dashboardContent" aria-live="polite">
        <p class="dashboard-empty">Memuat ringkasan nasabah…</p>
      </div>
    </section>
  <div class="wrap layout page-section" data-page="dashboard" style="grid-template-columns:minmax(0,1fr);margin-top:20px">
      <article class="card" id="saring-csv">
        <div class="eyebrow">Data aktif dasbor</div>
        <h2>Penyaringan daftar CSV</h2>
        <p class="small">Unggah daftar nasabah terbaru. Setelah unggahan berhasil, berkas tersebut menjadi data aktif, kemudian dasbor indikator kinerja dan daftar nasabah berubah mengikuti isinya. Unggahan berikutnya mengganti data aktif sebelumnya.</p>
        <a class="template-link" href="template-csv" download="template-bank-deposito.csv">Unduh contoh berkas CSV</a>
        <details class="csv-help">
          <summary>Data wajib dalam berkas</summary>
          <p>Berkas harus memuat 19 data wajib mengenai nasabah, riwayat penawaran, dan kondisi ekonomi pada saat penawaran. Cara yang paling aman adalah menggunakan nama kolom dari contoh berkas.</p>
          <p>Nama kolom pada contoh: <code>age, job, marital, education, default, housing, loan, contact, month, day_of_week, campaign, pdays, previous, poutcome, emp.var.rate, cons.price.idx, cons.conf.idx, euribor3m, nr.employed</code>.</p>
          <p>Beberapa nama kolom dalam bahasa Indonesia juga dapat diterima, misalnya usia, pekerjaan, pendidikan, kredit_rumah, bulan, dan hari. Pemisah koma atau titik koma dapat digunakan. Angka desimal Indonesia, misalnya 1,1, juga diterima.</p>
          <p>Kolom <code>customer_id</code> dapat disertakan sebagai kode nasabah. Kolom tambahan akan diabaikan. Kolom lama telepon tidak perlu diisi dan tidak digunakan. Apabila data nasabah belum diketahui, tuliskan <code>belum-ada-data</code> pada kolom pekerjaan, status perkawinan, pendidikan, riwayat gagal bayar, kredit rumah, atau pinjaman lain.</p>
          <p>Baris dengan data yang belum lengkap atau tidak dapat dibaca akan dipisahkan dan diberi keterangan. Ukuran berkas maksimum adalah 10 MB.</p>
        </details>
        <form id="uploadForm" class="upload-box">
          <label for="csvFile">Berkas daftar nasabah</label>
          <input id="csvFile" name="file" type="file" accept=".csv,text/csv" required>
          <div class="form-actions">
            <button class="secondary" type="submit">Saring daftar nasabah</button>
          </div>
        </form>
        <div id="uploadResult" class="result result-empty" aria-live="polite">Urutan nasabah yang perlu dihubungi akan muncul di sini.</div>
      </article>

  </div>

    <section class="card history-card page-section" id="daftar-tindak-lanjut" data-page="nasabah" aria-labelledby="customerListTitle" hidden>
      <div class="page-head">
        <div class="eyebrow">Daftar tindak lanjut</div>
        <h2 id="customerListTitle">Daftar nasabah untuk tindak lanjut</h2>
        <p class="dashboard-source"><span id="customerSource">Daftar ini mengikuti data aktif.</span> Pilih kartu nasabah untuk membuka rinciannya.</p>
      </div>
      <div id="customerListContent" class="history-content">
        <div class="customer-tools">
          <div class="customer-tabs" role="tablist" aria-label="Penyaring status nasabah">
            <button class="customer-tab" type="button" role="tab" aria-selected="true" data-customer-tab="all">Semua</button>
            <button class="customer-tab" type="button" role="tab" aria-selected="false" data-customer-tab="priority">Prioritas untuk dihubungi</button>
            <button class="customer-tab" type="button" role="tab" aria-selected="false" data-customer-tab="not_priority">Belum menjadi prioritas</button>
          </div>
          <input id="customerSearch" class="customer-search" type="search" placeholder="Cari kode, pekerjaan, atau status…" aria-label="Cari nasabah">
        </div>
        <div id="customerSummary" class="customer-summary" aria-live="polite"></div>
        <div id="customerList" aria-live="polite">
          <p class="dashboard-empty">Daftar nasabah sedang dimuat.</p>
        </div>
        <button id="customerMore" class="customer-more" type="button" hidden>Tampilkan data berikutnya</button>
      </div>
    </section>
    <section class="card history-card page-section" id="riwayat-pemeriksaan" data-page="riwayat-pemeriksaan" aria-labelledby="historyTitle" hidden>
      <div class="page-head">
        <div class="eyebrow">Catatan hasil prediksi</div>
        <h2 id="historyTitle">Riwayat pemeriksaan</h2>
        <p class="dashboard-source">Hasil pemeriksaan terbaru yang tercatat, termasuk catatan lama dari berbagai sumber.</p>
      </div>
      <div id="historyContent" class="history-content">
        <div id="historyList" aria-live="polite">
          <p class="dashboard-empty">Memuat riwayat pemeriksaan…</p>
        </div>
      </div>
    </section>
    <section class="card history-card page-section" id="riwayat-percakapan" data-page="riwayat-percakapan" aria-labelledby="chatHistoryTitle" hidden>
      <div class="page-head">
        <div class="eyebrow">Catatan jawaban asisten</div>
        <h2 id="chatHistoryTitle">Riwayat percakapan asisten</h2>
        <p class="dashboard-source">Pertanyaan, jawaban, keyakinan, batas terendah, keputusan, dan sumber resmi yang digunakan.</p>
      </div>
      <div id="chatHistoryContent" class="history-content">
        <div id="chatHistoryList" aria-live="polite">
          <p class="dashboard-empty">Memuat riwayat percakapan…</p>
        </div>
      </div>
    </section>
  </div>
  <div class="wrap">
    <footer>Syarat deposito setiap bank dapat berbeda dan berubah. Peluang yang ditampilkan merupakan alat bantu untuk menentukan urutan tindak lanjut, bukan jaminan bahwa nasabah akan mengambil deposito. Keputusan untuk menghubungi nasabah tetap harus mengikuti kebijakan bank dan persetujuan nasabah.</footer>
  </div>
</main>

<div id="customerModalBackdrop" class="customer-modal-backdrop" hidden>
  <section class="customer-modal" role="dialog" aria-modal="true" aria-labelledby="customerModalTitle">
    <div class="customer-modal-head">
      <div>
        <div class="eyebrow">Rincian nasabah</div>
        <h2 id="customerModalTitle">Nasabah</h2>
      </div>
      <button id="customerModalClose" class="customer-modal-close" type="button" aria-label="Tutup rincian nasabah">×</button>
    </div>
    <div id="customerModalContent"></div>
  </section>
</div>

<button id="chatLauncher" class="chat-launcher" type="button" aria-label="Buka panel percakapan Asisten Deposito" aria-expanded="false" aria-controls="chatPanel">
  <svg class="icon-chat" viewBox="0 0 24 24" aria-hidden="true"><path d="M21 11.5a8.5 8.5 0 0 1-8.5 8.5c-1.5 0-3-.4-4.2-1.1L3 20l1.1-5.3A8.5 8.5 0 1 1 21 11.5Z"/><path d="M8.5 10.5h.01M12 10.5h.01M15.5 10.5h.01"/></svg>
  <svg class="icon-close" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>
  <span class="launcher-dot" aria-hidden="true"></span>
</button>

<section id="chatPanel" class="chat-panel" role="dialog" aria-modal="false" aria-labelledby="chatTitle" aria-describedby="chatStatus" hidden>
  <header class="chat-header">
    <div class="agent-avatar" aria-hidden="true">A</div>
    <div class="chat-title">
      <strong id="chatTitle">Asisten Deposito</strong>
      <span id="chatStatus"><i class="online-dot"></i> Siap membantu administrator</span>
    </div>
    <button id="chatClose" class="chat-close" type="button" aria-label="Tutup panel percakapan Asisten Deposito">×</button>
  </header>

  <div id="chatMessages" class="chat-messages" aria-live="polite" aria-label="Riwayat percakapan Asisten Deposito"></div>

  <div class="quick-prompts" aria-label="Contoh pertanyaan cepat">
    <button type="button" data-question="Berapa denda pencairan deposito sebelum jatuh tempo menurut BCA dan CIMB Niaga?">Denda pencairan BCA dan CIMB</button>
    <button type="button" data-question="Berapa batas penjaminan LPS untuk deposito dan apa syaratnya?">Batas penjaminan LPS</button>
    <button type="button" data-question="Bagaimana cara menyaring daftar nasabah dari berkas CSV?">Penyaringan daftar CSV</button>
  </div>

  <form id="chatForm" class="chat-form">
    <label for="chatInput" style="position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0)">Pertanyaan untuk Asisten Deposito</label>
    <textarea id="chatInput" rows="1" maxlength="2000" placeholder="Tulis pertanyaan untuk Asisten Deposito…" required></textarea>
    <button id="chatSend" class="send-button" type="submit" aria-label="Kirim pertanyaan">
      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M22 2 11 13"/><path d="m22 2-7 20-4-9-9-4 20-7Z"/></svg>
    </button>
  </form>
  <div class="chat-hint">Jawaban mengenai syarat deposito disertai sumber resmi. Panel percakapan dapat disembunyikan tanpa menghapus riwayat selama halaman belum dimuat ulang.</div>
</section>

<script>
let lastUploadResults = [];

function escapeHtml(value){
  return String(value ?? '').replace(/[&<>"']/g, char => ({
    '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;'
  }[char]));
}
function safeUrl(value){
  try{
    const url = new URL(String(value));
    return ['http:','https:'].includes(url.protocol) ? url.href : null;
  }catch{ return null; }
}
function friendlyError(data, fallback){
  if(data && typeof data.detail === 'string' && data.detail.trim()) return data.detail;
  return fallback;
}
async function readJson(response, fallback){
  const data = await response.json().catch(() => null);
  if(!response.ok) throw new Error(friendlyError(data, fallback));
  if(!data) throw new Error(fallback);
  return data;
}
function priority(label){
  if(label === 'berpeluang_ambil_deposito'){
    return {
      status:'Prioritas untuk dihubungi',
      action:'Hubungi nasabah ini lebih dulu. Sesuaikan penawaran dengan kebutuhan nasabah dan kebijakan bank.'
    };
  }
  return {
    status:'Belum menjadi prioritas',
    action:'Simpan nasabah ini untuk tindak lanjut berikutnya dan dahulukan nasabah dengan peluang lebih tinggi.'
  };
}
function formatPercent(value, digits=1){
  return (Number(value) * 100).toFixed(digits).replace('.', ',') + '%';
}

const knownRoutes = ['nasabah','riwayat-pemeriksaan','riwayat-percakapan'];
function appBasePath(){
  let path = window.location.pathname;
  for(const route of knownRoutes){
    if(path.endsWith('/' + route + '/')) return path.slice(0, -(route.length + 1));
    if(path.endsWith('/' + route)) return path.slice(0, -route.length);
  }
  if(!path.endsWith('/')) path += '/';
  return path;
}
function apiUrl(name){ return appBasePath() + name; }
function routeUrl(route, query=''){
  return appBasePath() + (route === 'dashboard' ? '' : route) + query;
}
function currentRoute(){
  const parts = window.location.pathname.split('/').filter(Boolean);
  const last = parts[parts.length - 1] || '';
  return knownRoutes.includes(last) ? last : 'dashboard';
}
const routeCopy = {
  dashboard:{badge:'Untuk administrator bank',title:'Cari nasabah berpotensi deposito',copy:'Dasbor ini mengikuti data aktif. Mulailah dengan data contoh, kemudian unggah berkas CSV untuk memperbarui indikator kinerja, grafik, dan daftar nasabah dengan data terbaru.'},
  nasabah:{badge:'Daftar tindak lanjut',title:'Nasabah berdasarkan data aktif',copy:'Daftar ini berubah mengikuti data contoh atau berkas CSV terakhir yang diunggah.'},
  'riwayat-pemeriksaan':{badge:'Catatan hasil prediksi',title:'Riwayat pemeriksaan',copy:'Lihat hasil prediksi terbaru yang tercatat dari berbagai sumber.'},
  'riwayat-percakapan':{badge:'Catatan jawaban asisten',title:'Riwayat percakapan asisten',copy:'Lihat pertanyaan, jawaban, keyakinan, keputusan, dan sumber resmi yang digunakan asisten.'}
};
function navigateTo(url, replace=false){
  const target = new URL(url, window.location.href);
  if(replace) history.replaceState({}, '', target);
  else history.pushState({}, '', target);
  applyRoute();
  window.scrollTo({top:0,behavior:'smooth'});
}
function applyRoute(){
  const route = currentRoute();
  document.body.dataset.route = route;
  document.querySelectorAll('[data-page]').forEach(section => {
    section.hidden = section.dataset.page !== route;
  });
  const copy = routeCopy[route] || routeCopy.dashboard;
  document.getElementById('heroBadge').textContent = copy.badge;
  document.getElementById('heroTitle').textContent = copy.title;
  document.getElementById('heroCopy').textContent = copy.copy;
  document.title = copy.title + ' | Layanan Deposito';
  document.querySelectorAll('[data-route-link]').forEach(link => {
    const original = new URL(link.getAttribute('href'), window.location.origin + appBasePath());
    link.href = routeUrl(link.dataset.routeLink, original.search + original.hash);
  });
  document.querySelectorAll('.menu-item').forEach(item => {
    const url = new URL(item.getAttribute('href'), window.location.href);
    const status = url.searchParams.get('status');
    const currentStatus = new URLSearchParams(window.location.search).get('status');
    const active = item.dataset.routeLink === route && (!status || status === currentStatus || (route === 'nasabah' && !currentStatus && status === 'prioritas'));
    item.classList.toggle('is-active', active);
  });
  if(route === 'nasabah'){
    const params = new URLSearchParams(window.location.search);
    const status = params.get('status');
    const filter = status === 'belum-prioritas' ? 'not_priority' : status === 'semua' ? 'all' : 'priority';
    const search = document.getElementById('customerSearch');
    if(params.has('q')) search.value = params.get('q') || '';
    setCustomerFilter(filter);
  }
  if(route === 'riwayat-pemeriksaan') loadPredictionHistory();
  if(route === 'riwayat-percakapan') loadChatHistory();
}
document.querySelectorAll('[data-route-link]').forEach(link => {
  link.addEventListener('click', event => {
    if(event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    closeMainMenu(false);
    navigateTo(link.href);
  });
});
window.addEventListener('popstate', applyRoute);
document.addEventListener('click', event => {
  const link = event.target.closest('[data-dashboard-anchor]');
  if(!link) return;
  event.preventDefault();
  closeMainMenu(false);
  const targetId = (link.getAttribute('href') || '#saring-csv').slice(1);
  const go = () => document.getElementById(targetId)?.scrollIntoView({behavior:'smooth',block:'start'});
  if(currentRoute() !== 'dashboard'){
    navigateTo(routeUrl('dashboard', '#' + targetId));
    setTimeout(go, 80);
  }else{
    history.replaceState({}, '', routeUrl('dashboard', '#' + targetId));
    go();
  }
});

let currentCustomerGroups = {priority:[], not_priority:[], priority_total:0, not_priority_total:0, shown_per_group:0};
let currentCustomerFilter = 'all';
let currentCustomerVisible = 20;
let lastCustomerButton = null;

function customerProfileValue(detail, label){
  const item = (detail.profile || []).find(entry => entry.label === label);
  return item ? item.value : '';
}
function filteredCustomers(){
  const priorityItems = Array.isArray(currentCustomerGroups.priority) ? currentCustomerGroups.priority : [];
  const notPriorityItems = Array.isArray(currentCustomerGroups.not_priority) ? currentCustomerGroups.not_priority : [];
  let items = currentCustomerFilter === 'priority'
    ? priorityItems
    : currentCustomerFilter === 'not_priority'
      ? notPriorityItems
      : [...priorityItems, ...notPriorityItems].sort((a,b) => Number(a.rank) - Number(b.rank));
  const query = document.getElementById('customerSearch').value.trim().toLocaleLowerCase('id-ID');
  if(query){
    items = items.filter(item => [
      item.customer_id,
      item.priority_status,
      customerProfileValue(item, 'Pekerjaan'),
      customerProfileValue(item, 'Status perkawinan'),
      customerProfileValue(item, 'Pendidikan'),
      customerProfileValue(item, 'Hasil penawaran sebelumnya')
    ].join(' ').toLocaleLowerCase('id-ID').includes(query));
  }
  return items;
}
function renderCustomerList(){
  const list = document.getElementById('customerList');
  const summary = document.getElementById('customerSummary');
  const moreButton = document.getElementById('customerMore');
  const priorityTotal = Number(currentCustomerGroups.priority_total || 0);
  const notPriorityTotal = Number(currentCustomerGroups.not_priority_total || 0);
  summary.innerHTML =
    '<span>' + priorityTotal.toLocaleString('id-ID') + ' prioritas dihubungi</span>' +
    '<span>' + notPriorityTotal.toLocaleString('id-ID') + ' belum prioritas</span>' +
    '<span>Pilih kartu nasabah untuk melihat rincian</span>';
  const items = filteredCustomers();
  if(!items.length){
    list.innerHTML = '<p class="dashboard-empty">Tidak ada nasabah yang sesuai dengan penyaring ini.</p>';
    moreButton.hidden = true;
    return;
  }
  const visibleItems = items.slice(0, currentCustomerVisible);
  let html = '<div class="customer-list">';
  for(const item of visibleItems){
    const displayRank = currentCustomerFilter === 'all' ? item.rank : (item.group_rank || item.rank);
    const job = customerProfileValue(item, 'Pekerjaan');
    const age = customerProfileValue(item, 'Usia');
    const previous = customerProfileValue(item, 'Hasil penawaran sebelumnya');
    html += '<button class="customer-item' + (item.is_priority ? '' : ' is-not-priority') + '" type="button" data-customer-rank="' + escapeHtml(item.rank) + '" data-display-rank="' + escapeHtml(displayRank) + '" data-customer-id="' + escapeHtml(item.customer_id) + '">' +
      '<span class="customer-rank">' + escapeHtml(displayRank) + '</span>' +
      '<span class="customer-main"><b>' + escapeHtml(item.customer_id) + '</b>' +
      '<span>' + escapeHtml([job, age, previous].filter(Boolean).join(' · ')) + '</span></span>' +
      '<span class="customer-score"><strong>' + formatPercent(item.probability) + '</strong><span>' + escapeHtml(item.priority_status) + '</span></span>' +
      '</button>';
  }
  html += '</div>';
  list.innerHTML = html;
  list.querySelectorAll('.customer-item').forEach(button => {
    button.addEventListener('click', () => {
      const rank = Number(button.dataset.customerRank);
      const detail = [...(currentCustomerGroups.priority || []), ...(currentCustomerGroups.not_priority || [])]
        .find(item => Number(item.rank) === rank && String(item.customer_id) === button.dataset.customerId);
      if(detail) openCustomerDetail(detail, button, Number(button.dataset.displayRank));
    });
  });
  moreButton.hidden = items.length <= currentCustomerVisible;
  moreButton.textContent = 'Tampilkan data berikutnya (' + Math.min(items.length, currentCustomerVisible).toLocaleString('id-ID') + ' dari ' + items.length.toLocaleString('id-ID') + ' yang telah dimuat)';
}
function setCustomerFilter(filter){
  currentCustomerFilter = ['all','priority','not_priority'].includes(filter) ? filter : 'all';
  currentCustomerVisible = 20;
  document.querySelectorAll('[data-customer-tab]').forEach(button => {
    button.setAttribute('aria-selected', String(button.dataset.customerTab === currentCustomerFilter));
  });
  if(currentRoute() === 'nasabah'){
    const status = currentCustomerFilter === 'not_priority' ? 'belum-prioritas' : currentCustomerFilter === 'all' ? 'semua' : 'prioritas';
    const params = new URLSearchParams(window.location.search);
    params.set('status', status);
    history.replaceState({}, '', routeUrl('nasabah', '?' + params.toString()));
  }
  renderCustomerList();
}
function detailGrid(items){
  return '<div class="customer-detail-grid">' + (items || []).map(item =>
    '<div><span>' + escapeHtml(item.label) + '</span><b>' + escapeHtml(item.value) + '</b></div>'
  ).join('') + '</div>';
}
function openCustomerDetail(detail, trigger=null, displayRank=null){
  lastCustomerButton = trigger;
  document.getElementById('customerModalTitle').textContent = detail.customer_id || 'Rincian nasabah';
  const notes = Array.isArray(detail.follow_up_notes) ? detail.follow_up_notes : [];
  document.getElementById('customerModalContent').innerHTML =
    '<div class="customer-detail-score">' +
    '<div><span>Urutan tindak lanjut</span><b>' + escapeHtml(displayRank || detail.rank) + '</b></div>' +
    '<div><span>Peluang mengambil deposito</span><b>' + formatPercent(detail.probability) + '</b></div>' +
    '<div><span>Status</span><b>' + escapeHtml(detail.priority_status) + '</b></div>' +
    '</div>' +
    '<div class="customer-recommendation' + (detail.is_priority ? '' : ' is-not-priority') + '">' +
    '<b>Saran tindak lanjut</b><br>' + escapeHtml(detail.recommendation || '') +
    (notes.length ? '<div class="customer-notes">' + notes.map(note => '<span>' + escapeHtml(note) + '</span>').join('') + '</div>' : '') +
    '</div>' +
    '<h3>Profil nasabah</h3>' + detailGrid(detail.profile) +
    '<h3>Kondisi ekonomi pada saat penawaran</h3>' + detailGrid(detail.economic_context);
  document.getElementById('customerModalBackdrop').hidden = false;
  document.body.style.overflow = 'hidden';
  document.getElementById('customerModalClose').focus({preventScroll:true});
}
function closeCustomerDetail(){
  const backdrop = document.getElementById('customerModalBackdrop');
  if(backdrop.hidden) return;
  backdrop.hidden = true;
  document.body.style.overflow = '';
  if(lastCustomerButton) lastCustomerButton.focus({preventScroll:true});
}
document.querySelectorAll('[data-customer-tab]').forEach(button => {
  button.addEventListener('click', () => setCustomerFilter(button.dataset.customerTab));
});
document.getElementById('customerSearch').addEventListener('input', () => {
  currentCustomerVisible = 20;
  renderCustomerList();
});
document.getElementById('customerMore').addEventListener('click', () => {
  currentCustomerVisible += 20;
  renderCustomerList();
});
document.getElementById('customerModalClose').addEventListener('click', closeCustomerDetail);
document.getElementById('customerModalBackdrop').addEventListener('click', event => {
  if(event.target === event.currentTarget) closeCustomerDetail();
});

let activeDashboard = null;
let activeDashboardSource = null;
let activeDashboardIsUpload = false;

function dashboardBar(label, valueText, widthPercent, note, filterName='', filterValue=''){
  const width = Math.max(0, Math.min(100, Number(widthPercent) || 0));
  const inner = '<div class="bar-label"><span>' + escapeHtml(label) + '</span><b>' + escapeHtml(valueText) + '</b></div>' +
    '<div class="bar-track" aria-hidden="true"><div class="bar-fill" style="width:' + width.toFixed(1) + '%"></div></div>' +
    (note ? '<div class="bar-note">' + escapeHtml(note) + '</div>' : '');
  if(!filterName) return '<div class="bar-row">' + inner + '</div>';
  return '<button class="bar-row bar-button" type="button" data-dashboard-filter="' + escapeHtml(filterName) + '" data-dashboard-value="' + escapeHtml(filterValue) + '" title="Saring dasbor menurut ' + escapeHtml(label) + '">' + inner + '</button>';
}
function dashboardRecords(){
  if(activeDashboard && Array.isArray(activeDashboard.records)) return activeDashboard.records;
  const groups = activeDashboard && activeDashboard.customers ? activeDashboard.customers : {};
  return [...(groups.priority || []), ...(groups.not_priority || [])].map(item => ({
    rank:item.rank,
    customer_id:item.customer_id,
    probability:item.probability,
    is_priority:item.is_priority,
    job:customerProfileValue(item, 'Pekerjaan'),
    marital:customerProfileValue(item, 'Status perkawinan'),
    previous_offer:customerProfileValue(item, 'Hasil penawaran sebelumnya')
  }));
}
function fillFilterOptions(selectId, values, allLabel){
  const select = document.getElementById(selectId);
  const current = select.value;
  const unique = [...new Set(values.filter(Boolean))].sort((a,b) => a.localeCompare(b, 'id-ID'));
  select.innerHTML = '<option value="">' + escapeHtml(allLabel) + '</option>' + unique.map(value =>
    '<option value="' + escapeHtml(value) + '">' + escapeHtml(value) + '</option>'
  ).join('');
  select.value = unique.includes(current) ? current : '';
}
function filteredDashboardRecords(){
  const job = document.getElementById('filterJob').value;
  const previous = document.getElementById('filterPrevious').value;
  const marital = document.getElementById('filterMarital').value;
  const band = document.getElementById('filterBand').value;
  let lower = null;
  let upper = null;
  if(band){
    [lower, upper] = band.split('-').map(Number);
  }
  return dashboardRecords().filter(item =>
    (!job || item.job === job) &&
    (!previous || item.previous_offer === previous) &&
    (!marital || item.marital === marital) &&
    (lower === null || (Number(item.probability) >= lower && Number(item.probability) < upper))
  );
}
function dimensionFromRecords(records, key){
  const groups = new Map();
  for(const item of records){
    const label = item[key] || 'Kelompok lain';
    if(!groups.has(label)) groups.set(label, {label,customers:0,priority_customers:0,probability_sum:0});
    const group = groups.get(label);
    group.customers += 1;
    group.priority_customers += item.is_priority ? 1 : 0;
    group.probability_sum += Number(item.probability) || 0;
  }
  return [...groups.values()].map(group => ({
    ...group,
    average_probability:group.customers ? group.probability_sum / group.customers : 0
  })).sort((a,b) => b.average_probability - a.average_probability || b.customers - a.customers);
}
function median(values){
  if(!values.length) return 0;
  const sorted = [...values].sort((a,b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}
function renderDashboardContent(){
  const content = document.getElementById('dashboardContent');
  if(!activeDashboard || !Number(activeDashboard.total_customers)){
    content.innerHTML = '<p class="dashboard-empty">Belum ada nasabah yang berhasil diperiksa pada data aktif ini. Unggah berkas CSV lain untuk memperbarui dasbor.</p>';
    return;
  }
  const records = filteredDashboardRecords();
  const total = records.length;
  const priorityTotal = records.filter(item => item.is_priority).length;
  const notPriorityTotal = total - priorityTotal;
  const probabilities = records.map(item => Number(item.probability) || 0);
  const average = total ? probabilities.reduce((sum,value) => sum + value, 0) / total : 0;
  const expected = probabilities.reduce((sum,value) => sum + value, 0);
  const highest = total ? Math.max(...probabilities) : 0;
  const filterActive = ['filterJob','filterPrevious','filterMarital','filterBand'].some(id => document.getElementById(id).value);
  let html = '<p class="dashboard-source">' + (filterActive
    ? 'Menampilkan <b>' + total.toLocaleString('id-ID') + '</b> dari ' + Number(activeDashboard.total_customers).toLocaleString('id-ID') + ' nasabah pada data aktif.'
    : 'Indikator dihitung dari seluruh <b>' + total.toLocaleString('id-ID') + '</b> nasabah pada data aktif.') + '</p>';
  html += '<div class="dashboard-metrics">' +
    '<a class="dashboard-metric" href="' + routeUrl('nasabah','?status=semua') + '" data-dynamic-route><strong>' + total.toLocaleString('id-ID') + '</strong><span>Nasabah diperiksa</span><small>Lihat seluruh nasabah</small></a>' +
    '<a class="dashboard-metric" href="' + routeUrl('nasabah','?status=prioritas') + '" data-dynamic-route><strong>' + priorityTotal.toLocaleString('id-ID') + '</strong><span>Prioritas untuk dihubungi</span><small>' + formatPercent(total ? priorityTotal / total : 0) + ' dari data hasil penyaringan</small></a>' +
    '<a class="dashboard-metric" href="' + routeUrl('nasabah','?status=belum-prioritas') + '" data-dynamic-route><strong>' + notPriorityTotal.toLocaleString('id-ID') + '</strong><span>Belum menjadi prioritas</span><small>Tindak lanjut dapat ditunda</small></a>' +
    '<div class="dashboard-metric"><strong>' + formatPercent(average) + '</strong><span>Rata-rata peluang</span><small>Nilai tengah ' + formatPercent(median(probabilities)) + '</small></div>' +
    '<div class="dashboard-metric"><strong>' + Math.round(expected).toLocaleString('id-ID') + '</strong><span>Perkiraan jumlah nasabah berpotensi</span><small>Jumlah peluang seluruh nasabah hasil penyaringan</small></div>' +
    '<div class="dashboard-metric"><strong>' + formatPercent(highest) + '</strong><span>Peluang tertinggi</span><small>Nasabah teratas pada hasil penyaringan ini</small></div>' +
    '<div class="dashboard-metric"><strong>' + formatPercent(total ? priorityTotal / total : 0) + '</strong><span>Proporsi nasabah prioritas</span><small>Dari data yang sedang ditampilkan</small></div>' +
    '<a class="dashboard-metric" href="#saring-csv" data-dashboard-anchor><strong>CSV</strong><span>Ubah data aktif</span><small>Dasbor berubah setelah unggahan berhasil</small></a>' +
    '</div>';

  const bands = [
    ['Di bawah 5%',0,0.05,'0-0.05'],
    ['5% sampai di bawah 10%',0.05,0.10,'0.05-0.10'],
    ['10% sampai di bawah 20%',0.10,0.20,'0.10-0.20'],
    ['20% sampai di bawah 40%',0.20,0.40,'0.20-0.40'],
    ['40% ke atas',0.40,1.01,'0.40-1.01']
  ];
  const bandCounts = bands.map(([label,lower,upper,value]) => ({
    label,
    value,
    count:records.filter(item => Number(item.probability) >= lower && Number(item.probability) < upper).length
  }));
  const maxBandCount = Math.max(1, ...bandCounts.map(item => item.count));
  const selectedBand = document.getElementById('filterBand').value;
  html += '<div class="dashboard-grid"><section class="dashboard-panel"><h3>Sebaran peluang</h3><div class="column-chart">';
  for(const item of bandCounts){
    const height = Math.max(3, item.count / maxBandCount * 100);
    html += '<button class="column-item' + (selectedBand === item.value ? ' is-selected' : '') + '" type="button" data-dashboard-filter="filterBand" data-dashboard-value="' + escapeHtml(item.value) + '" title="Saring dasbor menurut ' + escapeHtml(item.label) + '">' +
      '<span class="column-value">' + item.count.toLocaleString('id-ID') + '<br>' + formatPercent(total ? item.count / total : 0) + '</span>' +
      '<span class="column-track"><span class="column-fill" style="height:' + height.toFixed(1) + '%"></span></span>' +
      '<span class="column-label">' + escapeHtml(item.label) + '</span></button>';
  }
  html += '</div><p class="chart-note">Pilih satu kolom untuk menyaring indikator dan grafik lain menurut kelompok peluang tersebut.</p></section>';

  const priorityShare = total ? priorityTotal / total : 0;
  const priorityDegrees = Math.max(0, Math.min(360, priorityShare * 360));
  html += '<section class="dashboard-panel"><h3>Komposisi prioritas</h3><div class="donut-wrap">' +
    '<div class="donut" role="img" aria-label="Nasabah prioritas ' + formatPercent(priorityShare) + ' dari data hasil penyaringan" style="background:conic-gradient(#7da83a 0deg ' + priorityDegrees.toFixed(1) + 'deg,#dbe4ee ' + priorityDegrees.toFixed(1) + 'deg 360deg)">' +
    '<div class="donut-center"><strong>' + formatPercent(priorityShare) + '</strong><span>prioritas</span></div></div>' +
    '<div class="donut-legend">' +
    '<a href="' + routeUrl('nasabah','?status=prioritas') + '" data-dynamic-route><i class="legend-dot priority"></i><span><b>Prioritas untuk dihubungi</b><span>Hubungi terlebih dahulu</span></span><strong>' + priorityTotal.toLocaleString('id-ID') + '</strong></a>' +
    '<a href="' + routeUrl('nasabah','?status=belum-prioritas') + '" data-dynamic-route><i class="legend-dot not-priority"></i><span><b>Belum menjadi prioritas</b><span>Tindak lanjut dapat ditunda</span></span><strong>' + notPriorityTotal.toLocaleString('id-ID') + '</strong></a>' +
    '</div></div></section>';

  const panels = [
    ['Peluang menurut pekerjaan','job','filterJob'],
    ['Hasil penawaran sebelumnya','previous_offer','filterPrevious'],
    ['Peluang menurut status nikah','marital','filterMarital']
  ];
  for(const [title,key,filterId] of panels){
    html += '<section class="dashboard-panel"><h3>' + escapeHtml(title) + '</h3><div class="bar-list">';
    for(const item of dimensionFromRecords(records, key).slice(0,8)){
      html += dashboardBar(
        item.label,
        formatPercent(item.average_probability),
        item.average_probability * 100,
        item.customers.toLocaleString('id-ID') + ' nasabah · ' + item.priority_customers.toLocaleString('id-ID') + ' prioritas',
        filterId,
        item.label
      );
    }
    if(key === 'job') html += '<p class="chart-note">Grafik menampilkan delapan pekerjaan dengan rata-rata peluang tertinggi.</p>';
    html += '</div></section>';
  }

  const topCustomers = [...records].sort((a,b) => Number(b.probability) - Number(a.probability)).slice(0,5);
  html += '<section class="dashboard-panel"><h3>Lima peluang tertinggi</h3><div class="top-customers">';
  for(const item of topCustomers){
    html += '<a class="top-customer" href="' + routeUrl('nasabah','?status=' + (item.is_priority ? 'prioritas' : 'belum-prioritas') + '&q=' + encodeURIComponent(item.customer_id)) + '" data-dynamic-route>' +
      '<span class="customer-rank">' + escapeHtml(item.rank) + '</span>' +
      '<span><b>' + escapeHtml(item.customer_id) + '</b><span>' + escapeHtml([item.job,item.marital,item.previous_offer].filter(Boolean).join(' · ')) + '</span></span>' +
      '<strong>' + formatPercent(item.probability) + '</strong></a>';
  }
  html += '</div></section></div>';
  content.innerHTML = html;
  content.querySelectorAll('[data-dashboard-filter]').forEach(button => {
    button.addEventListener('click', () => {
      const select = document.getElementById(button.dataset.dashboardFilter);
      select.value = select.value === button.dataset.dashboardValue ? '' : button.dataset.dashboardValue;
      renderDashboardContent();
    });
  });
  content.querySelectorAll('[data-dynamic-route]').forEach(link => {
    link.addEventListener('click', event => {
      if(event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      navigateTo(link.href);
    });
  });
}
function sourceLabelText(source){
  if(source && source.type === 'upload'){
    const uploadedAt = source.uploaded_at ? new Date(source.uploaded_at) : null;
    const timeText = uploadedAt && !Number.isNaN(uploadedAt.getTime()) ? ' · ' + uploadedAt.toLocaleString('id-ID') : '';
    return 'Sumber data: berkas CSV aktif · ' + (source.filename || 'berkas CSV') + timeText;
  }
  return 'Sumber data: data contoh untuk dasbor';
}
function renderDashboard(dashboard, source){
  activeDashboard = dashboard;
  activeDashboardSource = source || {type:'example'};
  activeDashboardIsUpload = activeDashboardSource.type === 'upload';
  const label = sourceLabelText(activeDashboardSource);
  document.getElementById('dashboardSource').textContent = label;
  document.getElementById('customerSource').textContent = label + '.';
  document.getElementById('backToExampleDashboard').hidden = !activeDashboardIsUpload;
  currentCustomerGroups = dashboard && dashboard.customers
    ? dashboard.customers
    : {priority:[], not_priority:[], priority_total:0, not_priority_total:0, shown_per_group:0};
  currentCustomerVisible = 20;
  const records = dashboardRecords();
  fillFilterOptions('filterJob', records.map(item => item.job), 'Semua pekerjaan');
  fillFilterOptions('filterPrevious', records.map(item => item.previous_offer), 'Semua hasil');
  fillFilterOptions('filterMarital', records.map(item => item.marital), 'Semua status');
  renderCustomerList();
  renderDashboardContent();
}
async function loadDashboard(){
  const data = await readJson(await fetch(apiUrl('dashboard-data')), 'Dasbor belum dapat dimuat. Silakan muat ulang halaman.');
  renderDashboard(data.dashboard, data.source);
  if(data.source && data.source.type === 'upload' && data.upload){
    restoreUploadResult(data.upload, data.source);
  }
  return data;
}
['filterJob','filterPrevious','filterMarital','filterBand'].forEach(id => {
  document.getElementById(id).addEventListener('change', renderDashboardContent);
});
document.getElementById('resetDashboardFilters').addEventListener('click', () => {
  ['filterJob','filterPrevious','filterMarital','filterBand'].forEach(id => {
    document.getElementById(id).value = '';
  });
  renderDashboardContent();
});
document.getElementById('backToExampleDashboard').addEventListener('click', async () => {
  try{
    await readJson(await fetch(apiUrl('dashboard-data/reset'), {method:'POST'}), 'Data contoh belum dapat dimuat kembali.');
    lastUploadResults = [];
    document.getElementById('uploadResult').className = 'result result-empty';
    document.getElementById('uploadResult').textContent = 'Urutan nasabah yang perlu dihubungi akan muncul di sini.';
    await loadDashboard();
  }catch(error){
    document.getElementById('dashboardContent').innerHTML = '<p class="dashboard-empty">' + escapeHtml(error.message) + '</p>';
  }
});

let predictionHistoryLoaded = false;
async function loadPredictionHistory(){
  const list = document.getElementById('historyList');
  try{
    const data = await readJson(
      await fetch(apiUrl('prediction-history?limit=20')),
      'Riwayat pemeriksaan belum dapat dimuat. Silakan coba kembali nanti.'
    );
    const items = Array.isArray(data.items) ? data.items : [];
    predictionHistoryLoaded = true;
    if(!items.length){
      list.innerHTML = '<p class="dashboard-empty">Belum ada hasil pemeriksaan yang tercatat.</p>';
      return;
    }
    let html = '<div class="history-list">';
    for(const item of items){
      const when = new Date(item.created_at);
      const timeText = Number.isNaN(when.getTime())
        ? 'Waktu tidak tersedia'
        : when.toLocaleString('id-ID');
      html += '<div class="history-item">' +
        '<div><span>Waktu</span><b>' + escapeHtml(timeText) + '</b></div>' +
        '<div><span>Sumber pemeriksaan</span><b>' + escapeHtml(item.source_label || 'Pemeriksaan tercatat') + '</b></div>' +
        '<div><span>Kode nasabah</span><b>' + escapeHtml(item.customer_id_masked || 'Tanpa kode') + '</b></div>' +
        '<div class="history-score"><span>Peluang</span><b>' + formatPercent(item.probability) + '</b><span>' + escapeHtml(item.priority_status || '') + '</span></div>' +
        '</div>';
    }
    html += '</div>';
    list.innerHTML = html;
  }catch(error){
    list.innerHTML = '<p class="dashboard-empty">' + escapeHtml(error.message) + '</p>';
  }
}

function refreshPredictionHistory(){
  if(predictionHistoryLoaded || currentRoute() === 'riwayat-pemeriksaan'){
    loadPredictionHistory();
  }
}

let chatHistoryLoaded = false;
async function loadChatHistory(){
  const list = document.getElementById('chatHistoryList');
  try{
    const data = await readJson(
      await fetch(apiUrl('chat-history?limit=20')),
      'Riwayat percakapan belum dapat dimuat. Silakan coba kembali nanti.'
    );
    const items = Array.isArray(data.items) ? data.items : [];
    chatHistoryLoaded = true;
    if(!items.length){
      list.innerHTML = '<p class="dashboard-empty">Belum ada percakapan asisten yang tercatat.</p>';
      return;
    }
    let html = '<div class="chat-history-list">';
    for(const item of items){
      const when = new Date(item.created_at);
      const timeText = Number.isNaN(when.getTime())
        ? 'Waktu tidak tersedia'
        : when.toLocaleString('id-ID');
      const hasConfidence = item.confidence_level !== null && item.confidence_level !== undefined;
      const confidenceText = hasConfidence
        ? 'Keyakinan ' + (item.confidence_label || 'Belum dinilai') + ' · ' + formatPercent(item.confidence_level)
        : 'Keyakinan tidak diterapkan';
      const minimumText = hasConfidence
        ? 'Batas terendah ' + formatPercent(item['confidence_' + 'thres' + 'hold'])
        : 'Tanpa pencarian keterangan resmi';
      const held = ['abstained_low_confidence','partial_low_confidence','refused'].includes(item.status);
      html += '<article class="chat-history-item">' +
        '<div class="chat-history-head"><div><span>Waktu</span><b>' + escapeHtml(timeText) + '</b><span>' + escapeHtml(item.route_label || 'Percakapan asisten') + '</span></div>' +
        '<span class="chat-decision' + (held ? ' is-held' : '') + '">' + escapeHtml(item.decision || item.status_label || 'Tercatat') + '</span></div>' +
        '<div class="chat-history-text">' +
        '<div><span>Pertanyaan</span><p>' + escapeHtml(item.question || '') + '</p></div>' +
        '<div><span>Jawaban asisten</span><p>' + escapeHtml(item.answer || '') + '</p></div>' +
        '</div>' +
        '<div class="chat-history-meta">' +
        '<span>' + escapeHtml(confidenceText) + '</span>' +
        '<span>' + escapeHtml(minimumText) + '</span>' +
        '<span>Status: ' + escapeHtml(item.status_label || item.status || 'Tercatat') + '</span>' +
        (item.prediction_probability !== null && item.prediction_probability !== undefined
          ? '<span>Peluang nasabah ' + formatPercent(item.prediction_probability) + '</span>'
          : '') +
        '</div>';
      const sources = Array.isArray(item.sources) ? item.sources : [];
      if(sources.length){
        html += '<div class="chat-history-sources">';
        for(const source of sources){
          const url = safeUrl(source.url);
          const label = (source.publisher || 'Sumber resmi') + ' · ' + (source.title || 'Dokumen deposito');
          html += url
            ? '<a href="' + escapeHtml(url) + '" target="_blank" rel="noopener noreferrer">' + escapeHtml(label) + '</a>'
            : '<span>' + escapeHtml(label) + '</span>';
        }
        html += '</div>';
      }
      html += '</article>';
    }
    html += '</div>';
    list.innerHTML = html;
  }catch(error){
    list.innerHTML = '<p class="dashboard-empty">' + escapeHtml(error.message) + '</p>';
  }
}

function refreshChatHistory(){
  if(chatHistoryLoaded || currentRoute() === 'riwayat-percakapan'){
    loadChatHistory();
  }
}

function downloadUploadResults(){
  if(!lastUploadResults.length) return;
  const rows = [['customer_id','peluang_persen','status_prioritas']];
  for(const result of lastUploadResults){
    const id = result.customer_id || ('baris-' + (result.row_number || ''));
    rows.push([id, (Number(result.probability) * 100).toFixed(2).replace('.', ','), priority(result.label).status]);
  }
  const csv = rows.map(row => row.map(value => '"' + String(value).replaceAll('"','""') + '"').join(';')).join('\n');
  const blob = new Blob(['\ufeff' + csv], {type:'text/csv;charset=utf-8'});
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = 'daftar-prioritas-nasabah.csv';
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function renderUploadResult(data, source){
  const box = document.getElementById('uploadResult');
  const results = Array.isArray(data.results) ? data.results : [];
  const summary = data.summary || {};
  const rowsIn = Number(summary.rows_in ?? data.cleaning?.rows_in ?? 0);
  const rowsChecked = Number(summary.rows_checked ?? results.length);
  const rowsFix = Number(summary.rows_need_fix ?? data.cleaning?.rows_rejected ?? 0);
  const rowsPriority = Number(summary.rows_priority ?? results.filter(result => result.label === 'berpeluang_ambil_deposito').length);
  box.classList.remove('result-empty');
  let html = '<div class="active-data-note"><span><b>Dasbor telah diperbarui.</b> Indikator kinerja, grafik, dan daftar nasabah sekarang menggunakan ' + escapeHtml(source?.filename || 'berkas CSV ini') + ' sebagai data aktif.</span><a href="#ringkasan-nasabah" data-dashboard-anchor>Lihat dasbor indikator kinerja</a></div>';
  html += '<div class="summary-grid" style="margin-top:16px">' +
    '<div class="summary-item"><strong>' + rowsIn.toLocaleString('id-ID') + '</strong><span>Data diterima</span></div>' +
    '<div class="summary-item"><strong>' + rowsChecked.toLocaleString('id-ID') + '</strong><span>Berhasil diperiksa</span></div>' +
    '<div class="summary-item"><strong>' + rowsPriority.toLocaleString('id-ID') + '</strong><span>Prioritas untuk dihubungi</span></div>' +
    '<div class="summary-item"><strong>' + rowsFix.toLocaleString('id-ID') + '</strong><span>Perlu diperbaiki</span></div></div>';
  const warnings = Array.isArray(data.cleaning?.warnings) ? data.cleaning.warnings : [];
  for(const warning of warnings){
    html += '<div class="notice">' + escapeHtml(warning) + '</div>';
  }
  const rejected = Array.isArray(data.rejected_sample) ? data.rejected_sample : [];
  if(rejected.length){
    html += '<div class="notice"><b>Contoh baris yang perlu diperbaiki</b>';
    for(const row of rejected.slice(0, 5)){
      const rowNumber = row._row_number ? 'Baris ' + row._row_number + ': ' : '';
      html += '<br>' + escapeHtml(rowNumber + (row.rejection_reason || 'Data belum lengkap.'));
    }
    html += '</div>';
  }
  if(results.length){
    html += '<p class="small">Urutan tindak lanjut disusun dari peluang tertinggi. Ditampilkan ' + Math.min(results.length, 20) + ' nasabah pertama dari ' + rowsChecked.toLocaleString('id-ID') + ' nasabah yang berhasil diperiksa.</p><div class="priority-list">';
    for(const [index, result] of results.slice(0, 20).entries()){
      const id = result.customer_id || ('Baris ' + (result.row_number || index + 2));
      const resultPriority = priority(result.label);
      html += '<button class="priority-item" type="button" data-upload-result-index="' + index + '"><span><b>' + escapeHtml(id) + '</b><small>Urutan ' + (index + 1) + ' · Pilih untuk melihat rincian</small></span>' +
        '<span class="priority-score"><strong>' + formatPercent(result.probability) + '</strong><span>' + escapeHtml(resultPriority.status) + '</span></span></button>';
    }
    html += '</div><button id="downloadResults" class="download-button" type="button">Unduh daftar tindak lanjut</button>';
  }else{
    html += '<p>Belum ada nasabah yang berhasil diperiksa. Dasbor tidak memuat nasabah dari berkas ini. Perbaiki data, kemudian unggah kembali untuk menggantinya.</p>';
  }
  box.innerHTML = html;
  const downloadButton = document.getElementById('downloadResults');
  if(downloadButton) downloadButton.addEventListener('click', downloadUploadResults);
  box.querySelectorAll('[data-upload-result-index]').forEach(button => {
    button.addEventListener('click', () => {
      const result = results[Number(button.dataset.uploadResultIndex)];
      if(result && result.detail) openCustomerDetail(result.detail, button);
    });
  });
  box.querySelectorAll('[data-dashboard-anchor]').forEach(link => {
    link.addEventListener('click', event => {
      event.preventDefault();
      document.getElementById('ringkasan-nasabah').scrollIntoView({behavior:'smooth',block:'start'});
    });
  });
}
function restoreUploadResult(upload, source){
  lastUploadResults = Array.isArray(upload.download_rows) ? upload.download_rows : [];
  renderUploadResult({
    summary:upload.summary || {},
    cleaning:upload.cleaning || {},
    rejected_sample:upload.rejected_sample || [],
    results:Array.isArray(upload.results_top) ? upload.results_top : []
  }, source);
}

document.getElementById('uploadForm').addEventListener('submit', async event => {
  event.preventDefault();
  const box = document.getElementById('uploadResult');
  const button = event.target.querySelector('button[type="submit"]');
  box.classList.remove('result-empty');
  box.textContent = 'Membaca daftar nasabah, menghitung peluang, dan memperbarui data dasbor…';
  button.disabled = true;
  try{
    const data = await readJson(await fetch(apiUrl('upload-csv'), {method:'POST', body:new FormData(event.target)}),
      'Daftar nasabah belum dapat dibaca. Periksa kembali berkas, kemudian coba kembali.');
    const results = Array.isArray(data.results) ? data.results : [];
    lastUploadResults = results;
    if(data.dashboard){
      ['filterJob','filterPrevious','filterMarital','filterBand'].forEach(id => {
        document.getElementById(id).value = '';
      });
      renderDashboard(data.dashboard, data.dashboard_source || {type:'upload'});
    }
    renderUploadResult(data, data.dashboard_source || {});
    refreshPredictionHistory();
  }catch(error){
    box.textContent = error.message;
  }finally{
    button.disabled = false;
  }
});

const menuButton = document.getElementById('menuButton');
const mainMenu = document.getElementById('mainMenu');
const menuBackdrop = document.getElementById('menuBackdrop');
const menuClose = document.getElementById('menuClose');

function openMainMenu(){
  menuBackdrop.hidden = false;
  mainMenu.hidden = false;
  mainMenu.setAttribute('aria-hidden', 'false');
  menuButton.setAttribute('aria-expanded', 'true');
  menuButton.setAttribute('aria-label', 'Tutup menu utama');
  requestAnimationFrame(() => mainMenu.classList.add('is-open'));
  document.body.style.overflow = 'hidden';
  setTimeout(() => menuClose.focus({preventScroll:true}), 60);
}
function closeMainMenu(returnFocus=true){
  if(mainMenu.hidden) return;
  mainMenu.classList.remove('is-open');
  mainMenu.setAttribute('aria-hidden', 'true');
  menuButton.setAttribute('aria-expanded', 'false');
  menuButton.setAttribute('aria-label', 'Buka menu utama');
  document.body.style.overflow = '';
  setTimeout(() => {
    mainMenu.hidden = true;
    menuBackdrop.hidden = true;
  }, 240);
  if(returnFocus) menuButton.focus({preventScroll:true});
}
menuButton.addEventListener('click', () => {
  if(mainMenu.hidden) openMainMenu();
  else closeMainMenu();
});
menuClose.addEventListener('click', () => closeMainMenu());
menuBackdrop.addEventListener('click', () => closeMainMenu());
const chatLauncher = document.getElementById('chatLauncher');
const chatPanel = document.getElementById('chatPanel');
const chatClose = document.getElementById('chatClose');
const chatMessages = document.getElementById('chatMessages');
const chatForm = document.getElementById('chatForm');
const chatInput = document.getElementById('chatInput');
const chatSend = document.getElementById('chatSend');
let chatBusy = false;

function scrollChat(){
  requestAnimationFrame(() => { chatMessages.scrollTop = chatMessages.scrollHeight; });
}
function appendMessage(role, html){
  const row = document.createElement('div');
  row.className = 'message-row ' + role;
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.innerHTML = html;
  row.appendChild(bubble);
  chatMessages.appendChild(row);
  scrollChat();
  return row;
}
function appendTextMessage(role, text){
  return appendMessage(role, '<p>' + escapeHtml(text) + '</p>');
}
function openChat(){
  chatPanel.hidden = false;
  chatPanel.classList.remove('is-closing');
  chatLauncher.setAttribute('aria-expanded', 'true');
  chatLauncher.setAttribute('aria-label', 'Tutup panel percakapan Asisten Deposito');
  setTimeout(() => chatInput.focus({preventScroll:true}), 60);
  scrollChat();
}
function closeChat(returnFocus=true){
  if(chatPanel.hidden) return;
  chatPanel.classList.add('is-closing');
  chatLauncher.setAttribute('aria-expanded', 'false');
  chatLauncher.setAttribute('aria-label', 'Buka panel percakapan Asisten Deposito');
  setTimeout(() => {
    chatPanel.hidden = true;
    chatPanel.classList.remove('is-closing');
    if(returnFocus) chatLauncher.focus({preventScroll:true});
  }, 210);
}
function toggleChat(){
  if(chatPanel.hidden) openChat(); else closeChat(false);
}
chatLauncher.addEventListener('click', toggleChat);
chatClose.addEventListener('click', () => closeChat(true));
document.getElementById('openAssistantCard').addEventListener('click', openChat);
document.addEventListener('keydown', event => {
  if(event.key !== 'Escape') return;
  if(!document.getElementById('customerModalBackdrop').hidden) closeCustomerDetail();
  else if(!mainMenu.hidden) closeMainMenu();
  else if(!chatPanel.hidden) closeChat(true);
});

appendTextMessage('agent', 'Selamat datang. Saya Asisten Deposito. Saya dapat membantu menyaring daftar nasabah dari berkas CSV, menyusun prioritas tindak lanjut, dan menjelaskan syarat deposito berdasarkan keterangan resmi BCA, CIMB Niaga, dan LPS.');

function renderAgentAnswer(data){
  let html = '<p>' + escapeHtml(data.answer || 'Mohon maaf, jawaban belum tersedia. Silakan coba kembali.') + '</p>';
  const sources = Array.isArray(data.sources) ? data.sources : [];
  if(sources.length && ['Sedang','Tinggi'].includes(data.confidence_label)){
    html += '<div class="confidence-note">Keyakinan jawaban: ' + escapeHtml(data.confidence_label) + '</div>';
  }
  if(sources.length){
    html += '<div class="sources" aria-label="Sumber resmi">';
    for(const source of sources){
      const url = safeUrl(source.url);
      const title = escapeHtml(source.publisher || 'Sumber resmi') + ' — ' + escapeHtml(source.title || 'Keterangan deposito') + (source.page ? ' · halaman ' + escapeHtml(source.page) : '');
      const excerpt = escapeHtml(source.excerpt || '');
      if(url){
        html += '<a class="source-card" href="' + escapeHtml(url) + '" target="_blank" rel="noopener noreferrer"><b>' + title + '</b><span>' + excerpt + '</span><span>Buka keterangan resmi ↗</span></a>';
      }else{
        html += '<div class="source-card"><b>' + title + '</b><span>' + excerpt + '</span></div>';
      }
    }
    html += '</div>';
  }
  return html;
}

async function askAgent(question){
  const cleanQuestion = String(question || '').trim();
  if(!cleanQuestion || chatBusy) return;
  openChat();
  appendTextMessage('user', cleanQuestion);
  chatInput.value = '';
  chatInput.style.height = 'auto';
  chatBusy = true;
  chatSend.disabled = true;
  const typingRow = appendMessage('agent', '<span class="typing" aria-label="Asisten sedang menyiapkan jawaban"><i></i><i></i><i></i></span>');
  try{
    const payload = {
      question: cleanQuestion,
      customer: null
    };
    const data = await readJson(await fetch(apiUrl('agent/ask'), {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify(payload)
    }), 'Mohon maaf, jawaban belum dapat disiapkan. Silakan coba kembali.');
    typingRow.remove();
    appendMessage('agent', renderAgentAnswer(data));
    refreshChatHistory();
    if(data.prediction) refreshPredictionHistory();
  }catch(error){
    typingRow.remove();
    appendTextMessage('agent', error.message);
  }finally{
    chatBusy = false;
    chatSend.disabled = false;
    chatInput.focus({preventScroll:true});
    scrollChat();
  }
}

chatForm.addEventListener('submit', event => {
  event.preventDefault();
  askAgent(chatInput.value);
});
chatInput.addEventListener('keydown', event => {
  if(event.key === 'Enter' && !event.shiftKey){
    event.preventDefault();
    chatForm.requestSubmit();
  }
});
chatInput.addEventListener('input', () => {
  chatInput.style.height = 'auto';
  chatInput.style.height = Math.min(chatInput.scrollHeight, 120) + 'px';
});
document.querySelectorAll('.quick-prompts button').forEach(button => {
  button.addEventListener('click', () => {
    askAgent(button.dataset.question);
  });
});
document.querySelector('.template-link').href = apiUrl('template-csv');
applyRoute();
loadDashboard().catch(error => {
  document.getElementById('dashboardContent').innerHTML = '<p class="dashboard-empty">' + escapeHtml(error.message) + '</p>';
});
</script>
</body>
</html>
"""


def create_app(
    model_path: str | Path | None = None,
    database_url: str | None = None,
    rag_index_path: str | Path | None = None,
) -> FastAPI:
    resolved_model_path = Path(model_path or os.getenv("MODEL_PATH", "artifacts/champion.joblib"))
    resolved_database_url = database_url
    if resolved_database_url is None:
        resolved_database_url = os.getenv("DATABASE_URL") or None
    resolved_rag_index = Path(rag_index_path or os.getenv("RAG_INDEX_PATH", "data/rag/index.joblib"))

    model_service = ModelService(resolved_model_path)
    retriever = load_retriever(resolved_rag_index)
    agent = BankDepositAgent(model_service, retriever)
    example_dashboard_cache: dict[str, Any] | None = None
    active_datasets: dict[str, dict[str, Any]] = {}
    active_datasets_lock = threading.Lock()
    active_cookie_name = "bank_deposito_dataset"
    active_dataset_ttl_seconds = 2 * 60 * 60
    active_dataset_max_sessions = 20

    def cleanup_active_datasets(now: float | None = None) -> None:
        current = time.time() if now is None else now
        expired = [
            session_id
            for session_id, state in active_datasets.items()
            if float(state.get("expires_at", 0)) <= current
        ]
        for session_id in expired:
            active_datasets.pop(session_id, None)
        while len(active_datasets) > active_dataset_max_sessions:
            oldest = min(
                active_datasets,
                key=lambda session_id: float(
                    active_datasets[session_id].get("updated_at", 0)
                ),
            )
            active_datasets.pop(oldest, None)

    def get_active_dataset(request: Request) -> dict[str, Any] | None:
        session_id = request.cookies.get(active_cookie_name)
        if not session_id:
            return None
        with active_datasets_lock:
            cleanup_active_datasets()
            state = active_datasets.get(session_id)
            return dict(state) if state else None

    def save_active_dataset(
        request: Request,
        response: Response,
        state: dict[str, Any],
    ) -> None:
        session_id = request.cookies.get(active_cookie_name)
        if not session_id or len(session_id) > 128:
            session_id = str(uuid.uuid4())
        now = time.time()
        stored = {
            **state,
            "updated_at": now,
            "expires_at": now + active_dataset_ttl_seconds,
        }
        with active_datasets_lock:
            active_datasets[session_id] = stored
            cleanup_active_datasets(now)
        forwarded_proto = request.headers.get("x-forwarded-proto", "")
        response.set_cookie(
            key=active_cookie_name,
            value=session_id,
            max_age=active_dataset_ttl_seconds,
            path="/",
            httponly=True,
            secure=forwarded_proto == "https" or request.url.scheme == "https",
            samesite="lax",
        )

    def clear_active_dataset(request: Request, response: Response) -> None:
        session_id = request.cookies.get(active_cookie_name)
        if session_id:
            with active_datasets_lock:
                active_datasets.pop(session_id, None)
        response.delete_cookie(key=active_cookie_name, path="/")

    app = FastAPI(
        title="Bank Deposito Advisor API",
        description=(
            "Prediksi deposito berjangka dan agent LangChain LangGraph "
            "dengan retrieval dokumen resmi bank dan LPS."
        ),
        version="1.0.0",
        openapi_tags=[
            {"name": "System", "description": "Status layanan, model, dan RAG."},
            {"name": "Prediction", "description": "Prediksi dan unggahan CSV."},
            {"name": "Agent", "description": "Agent LangGraph dan sumber dokumen."},
        ],
    )

    def audit(
        result: dict[str, Any],
        payload: dict[str, Any],
        source: str = "form",
        batch_id: str | None = None,
    ) -> str | None:
        if not resolved_database_url:
            return None
        try:
            return record_prediction(
                resolved_database_url,
                customer_id=result.get("customer_id"),
                model_name=result["model_name"],
                model_version=result["model_version"],
                probability=result["probability"],
                label=result["label"],
                threshold=result["threshold"],
                payload=payload,
                source=source,
                batch_id=batch_id,
            )
        except Exception:
            return None

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/nasabah", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/nasabah/", response_class=HTMLResponse, include_in_schema=False)
    @app.get(
        "/riwayat-pemeriksaan",
        response_class=HTMLResponse,
        include_in_schema=False,
    )
    @app.get(
        "/riwayat-pemeriksaan/",
        response_class=HTMLResponse,
        include_in_schema=False,
    )
    @app.get(
        "/riwayat-percakapan",
        response_class=HTMLResponse,
        include_in_schema=False,
    )
    @app.get(
        "/riwayat-percakapan/",
        response_class=HTMLResponse,
        include_in_schema=False,
    )
    def home() -> str:
        return DASHBOARD

    @app.get("/health", tags=["System"])
    @app.get("/api/health", tags=["System"], include_in_schema=False)
    def health() -> dict[str, Any]:
        metadata = model_service.metadata
        return {
            "status": "ok",
            "model_loaded": model_service.loaded,
            "model_name": model_service.model_name,
            "model_version": model_service.model_version,
            "threshold": model_service.threshold,
            "test_roc_auc": metadata.get("champion_test", {}).get("roc_auc"),
            "agent": agent.status(),
        }

    @app.get("/dashboard-data", tags=["Prediction"])
    @app.get("/api/dashboard-data", tags=["Prediction"], include_in_schema=False)
    def dashboard_data(request: Request) -> dict[str, Any]:
        nonlocal example_dashboard_cache
        active = get_active_dataset(request)
        if active:
            return {
                "source": active["source"],
                "dashboard": active["dashboard"],
                "upload": {
                    "summary": active.get("summary") or {},
                    "cleaning": active.get("cleaning") or {},
                    "rejected_sample": active.get("rejected_sample") or [],
                    "results_top": active.get("results_top") or [],
                    "download_rows": active.get("download_rows") or [],
                },
            }
        if example_dashboard_cache is not None:
            return example_dashboard_cache
        if not resolved_database_url or not model_service.loaded:
            raise HTTPException(
                status_code=503,
                detail="Ringkasan nasabah belum siap. Silakan coba kembali nanti.",
            )
        try:
            frame = load_clean_customers(resolved_database_url)
            random_state = int(model_service.metadata.get("random_state", 42))
            test_frame = split_test_frame(frame, random_state=random_state)
            results = model_service.predict_frame(test_frame)
            dashboard = aggregate_dashboard(
                test_frame, results, example_ids=True
            )
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail="Ringkasan nasabah belum siap. Silakan coba kembali nanti.",
            ) from exc
        example_dashboard_cache = {
            "source": {
                "type": "example",
                "label": "Sumber data: data contoh",
            },
            "dashboard": dashboard,
        }
        return example_dashboard_cache

    @app.post("/dashboard-data/reset", tags=["Prediction"])
    @app.post(
        "/api/dashboard-data/reset", tags=["Prediction"], include_in_schema=False
    )
    def reset_dashboard_data(request: Request, response: Response) -> dict[str, Any]:
        clear_active_dataset(request, response)
        return {
            "ok": True,
            "source": {
                "type": "example",
                "label": "Sumber data: data contoh",
            },
        }

    @app.get("/prediction-history", tags=["Prediction"])
    @app.get("/api/prediction-history", tags=["Prediction"], include_in_schema=False)
    def prediction_history(limit: int = 20) -> dict[str, Any]:
        if not resolved_database_url:
            return {"items": [], "limit": max(1, min(limit, 50))}
        bounded_limit = max(1, min(limit, 50))
        try:
            items = load_prediction_history(
                resolved_database_url,
                limit=bounded_limit,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail="Riwayat pemeriksaan belum siap. Silakan coba kembali nanti.",
            ) from exc
        return {"items": items, "limit": bounded_limit}

    @app.get("/chat-history", tags=["Agent"])
    @app.get("/api/chat-history", tags=["Agent"], include_in_schema=False)
    def chat_history(limit: int = 20) -> dict[str, Any]:
        if not resolved_database_url:
            return {"items": [], "limit": max(1, min(limit, 50))}
        bounded_limit = max(1, min(limit, 50))
        try:
            items = load_chat_history(
                resolved_database_url,
                limit=bounded_limit,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail="Riwayat percakapan belum siap. Silakan coba kembali nanti.",
            ) from exc
        return {"items": items, "limit": bounded_limit}

    @app.get("/model", tags=["System"])
    def model_info() -> dict[str, Any]:
        if not model_service.loaded:
            raise HTTPException(status_code=503, detail="Layanan pemeriksaan nasabah belum siap. Silakan coba kembali nanti.")
        metadata = model_service.metadata
        return {
            "model_name": model_service.model_name,
            "model_version": model_service.model_version,
            "threshold": model_service.threshold,
            "split_rows": metadata.get("split_rows"),
            "validation": metadata.get("champion_validation"),
            "test": metadata.get("champion_test"),
            "mlflow_registry_status": metadata.get("mlflow_registry_status"),
        }

    @app.get("/template-csv", tags=["Prediction"])
    @app.get("/api/template-csv", tags=["Prediction"], include_in_schema=False)
    def template_csv() -> Response:
        columns = ["customer_id", *FEATURE_COLUMNS]
        example = {
            "customer_id": "contoh-001",
            "age": 42,
            "job": "admin.",
            "marital": "married",
            "education": "university.degree",
            "default": "no",
            "housing": "yes",
            "loan": "no",
            "contact": "cellular",
            "month": "may",
            "day_of_week": "mon",
            "campaign": 1,
            "pdays": 999,
            "previous": 0,
            "poutcome": "nonexistent",
            "emp.var.rate": 1.1,
            "cons.price.idx": 93.994,
            "cons.conf.idx": -36.4,
            "euribor3m": 4.857,
            "nr.employed": 5191,
        }
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerow(example)
        return Response(
            content=buffer.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="template-bank-deposito.csv"'
            },
        )

    @app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
    @app.post("/api/predict", response_model=PredictResponse, tags=["Prediction"], include_in_schema=False)
    def predict(request: PredictRequest) -> PredictResponse:
        payload = request.to_payload()
        try:
            result = model_service.predict_payload(payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        audit(result, payload, source="form")
        return PredictResponse(**result)

    @app.post("/upload-csv", tags=["Prediction"])
    @app.post("/api/upload-csv", tags=["Prediction"], include_in_schema=False)
    async def upload_csv(
        request: Request,
        response: Response,
        file: UploadFile = File(...),
    ) -> dict[str, Any]:
        content = await file.read()
        if len(content) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Berkas terlalu besar. Ukuran berkas maksimum adalah 10 MB.",
            )
        try:
            cleaning = BankDepositCleaner.from_bytes(content, require_target=False).clean()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail="Berkas belum dapat dibaca. Pastikan berkas berformat CSV, kemudian coba kembali.",
            ) from exc

        summary = {
            "rows_in": int(cleaning.report["rows_in"]),
            "rows_checked": int(cleaning.report["rows_clean"]),
            "rows_need_fix": int(cleaning.report["rows_rejected"]),
            "rows_priority": 0,
        }
        if cleaning.clean.empty:
            dashboard = aggregate_dashboard(cleaning.clean, [])
            dashboard_source = {
                "type": "upload",
                "label": "Sumber data: berkas CSV terakhir",
                "filename": file.filename,
                "uploaded_at": datetime.now(timezone.utc).isoformat(),
            }
            rejected_sample = cleaning.rejected.head(20).to_dict(orient="records")
            payload = {
                "cleaning": cleaning.report,
                "summary": summary,
                "dashboard": dashboard,
                "dashboard_source": dashboard_source,
                "results": [],
                "results_truncated": False,
                "rejected_sample": rejected_sample,
                "active_dataset": True,
            }
            save_active_dataset(
                request,
                response,
                {
                    "source": dashboard_source,
                    "dashboard": dashboard,
                    "summary": summary,
                    "cleaning": cleaning.report,
                    "rejected_sample": rejected_sample,
                    "results_top": [],
                    "download_rows": [],
                },
            )
            return payload
        try:
            results = model_service.predict_frame(cleaning.clean)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        paired_results = list(zip(results, cleaning.clean.to_dict(orient="records")))
        paired_results.sort(key=lambda item: item[0]["probability"], reverse=True)
        sorted_results = []
        for rank, (result, row) in enumerate(paired_results, start=1):
            sorted_results.append(
                {
                    **result,
                    "detail": build_customer_detail(
                        row,
                        result,
                        rank=rank,
                        fallback_index=rank - 1,
                    ),
                }
            )
        summary["rows_priority"] = sum(
            result["label"] == "berpeluang_ambil_deposito" for result in sorted_results
        )
        # Privasi upload: profil mentah CSV tidak disimpan ke database.
        # Log hanya memakai payload minimal berupa nama file dan nomor baris.
        batch_id = str(uuid.uuid4())
        for result in results:
            audit(
                result,
                {
                    "filename": file.filename,
                    "row_number": result.get("row_number"),
                },
                source="file_csv",
                batch_id=batch_id,
            )
        dashboard = aggregate_dashboard(cleaning.clean, results)
        dashboard_source = {
            "type": "upload",
            "label": "Sumber data: berkas CSV terakhir",
            "filename": file.filename,
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
            "batch_id": batch_id,
        }
        rejected_sample = cleaning.rejected.head(20).to_dict(orient="records")
        download_rows = [
            {
                "customer_id": result.get("customer_id"),
                "row_number": result.get("row_number"),
                "probability": result["probability"],
                "label": result["label"],
            }
            for result in sorted_results
        ]
        payload = {
            "cleaning": cleaning.report,
            "summary": summary,
            "dashboard": dashboard,
            "dashboard_source": dashboard_source,
            "results": sorted_results,
            "results_truncated": False,
            "rejected_sample": rejected_sample,
            "active_dataset": True,
        }
        # Data aktif hanya disimpan sementara di memori server untuk sesi
        # browser ini, bukan ke database. Upload berikutnya menggantikannya
        # sehingga dashboard dan daftar nasabah langsung mengikuti CSV baru.
        save_active_dataset(
            request,
            response,
            {
                "source": dashboard_source,
                "dashboard": dashboard,
                "summary": summary,
                "cleaning": cleaning.report,
                "rejected_sample": rejected_sample,
                "results_top": sorted_results[:20],
                "download_rows": download_rows,
            },
        )
        return payload

    @app.get("/agent/status", tags=["Agent"])
    @app.get("/api/agent/status", tags=["Agent"], include_in_schema=False)
    def agent_status() -> dict[str, Any]:
        return agent.status()

    @app.post("/agent/ask", response_model=AgentResponse, tags=["Agent"])
    @app.post("/api/agent/ask", response_model=AgentResponse, tags=["Agent"], include_in_schema=False)
    def agent_ask(request: AgentRequest) -> AgentResponse:
        customer = request.customer.to_payload() if request.customer else None
        started_at = time.perf_counter()
        try:
            result = agent.ask(request.question, customer)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        prediction_id = None
        if result.get("prediction") and customer:
            prediction_id = audit(
                result["prediction"],
                customer,
                source="assistant",
            )
        chat_log_id = None
        if resolved_database_url:
            prediction = result.get("prediction") or {}
            prediction_label = prediction.get("label")
            try:
                chat_log_id = record_chat_log(
                    resolved_database_url,
                    question=request.question,
                    answer=str(result.get("answer") or ""),
                    route=str(result.get("route") or "unknown"),
                    status=str(result.get("status") or "unknown"),
                    confidence_level=result.get("confidence_level"),
                    confidence_label=result.get("confidence_label"),
                    confidence_threshold=float(
                        result.get("confidence_threshold") or 0.55
                    ),
                    sources=result.get("sources") or [],
                    tools_used=result.get("tools_used") or [],
                    gemini_used=bool(result.get("gemini_used")),
                    prediction_id=prediction_id,
                    prediction_probability=prediction.get("probability"),
                    prediction_priority_status=(
                        "Prioritas untuk dihubungi"
                        if prediction_label == "berpeluang_ambil_deposito"
                        else "Belum menjadi prioritas"
                        if prediction_label
                        else None
                    ),
                    latency_ms=max(
                        0,
                        round((time.perf_counter() - started_at) * 1000),
                    ),
                )
            except Exception:
                chat_log_id = None
        return AgentResponse(**result, chat_log_id=chat_log_id)

    return app


app = create_app()
