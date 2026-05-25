/**
 * DermAI — OTP Viewer Utility
 * Usage: node otp.js
 */

const fs = require('fs');
const path = require('path');

const OTP_FILE = path.join(__dirname, 'otp.txt');

function viewOTP() {
  if (fs.existsSync(OTP_FILE)) {
    const code = fs.readFileSync(OTP_FILE, 'utf8').trim();
    if (!code) return;
    const stats = fs.statSync(OTP_FILE);
    const lastUpdate = new Date(stats.mtime).toLocaleString();

    console.log("\n------------------------------------------------------------");
    console.log(`| ${"LATEST OTP CODE".padEnd(20)} | ${"RECORDED AT".padEnd(20)} |`);
    console.log("------------------------------------------------------------");
    console.log(`| \x1b[1m\x1b[32m${code.padEnd(20)}\x1b[0m | ${lastUpdate.padEnd(20)} |`);
    console.log("------------------------------------------------------------\n");
  }
}

console.log("\n🔍 OTP watcher is running. It will automatically print new OTPs here...");
viewOTP();

// Watch the file for changes
if (!fs.existsSync(OTP_FILE)) {
  fs.writeFileSync(OTP_FILE, ""); // create it so we can watch it
}

fs.watch(OTP_FILE, (eventType, filename) => {
  if (eventType === 'change') {
    setTimeout(viewOTP, 100); // small delay to ensure write completes
  }
});
