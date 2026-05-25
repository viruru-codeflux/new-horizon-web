import Sidebar from "@/components/layout/Sidebar";
import MobileNav from "@/components/layout/MobileNav";
import MobileHeader from "@/components/layout/MobileHeader";

export default function DashboardLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <div className="flex flex-col lg:flex-row min-h-screen">
      <MobileHeader />
      <Sidebar />
      <main className="flex-1 lg:ml-64 pb-20 lg:pb-0">{children}</main>
      <MobileNav />
    </div>
  );
}
