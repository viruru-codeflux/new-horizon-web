import DoctorSidebar from "@/components/layout/DoctorSidebar";
import DoctorMobileNav from "@/components/layout/DoctorMobileNav";
import MobileHeader from "@/components/layout/MobileHeader";

export default function DoctorLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <div className="flex flex-col lg:flex-row min-h-screen">
      <MobileHeader />
      <DoctorSidebar />
      <DoctorMobileNav />
      <main className="flex-1 lg:ml-64 pb-20 lg:pb-0">{children}</main>
    </div>
  );
}
